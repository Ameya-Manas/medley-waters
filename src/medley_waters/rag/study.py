"""A study for document search: which setup finds the answers in *these* documents? (SPEC Q-45 to Q-49)

    from medley_waters.rag.study import run_study

    report = run_study(["./manuals"], folder="mw-models/manuals-study", questions="questions.csv")
    report["verdict"]            # in words
    report["test"]["plain"]      # what plain mw rag index is worth on questions kept aside

1. Questions that know where their answer is written (``questions.py``) are cut in two, by
   document: some to compare setups, the others locked away.
2. Setups are compared with plain ``mw rag index``: passage sizes, keyword search, search by
   meaning or both, other embedding models, titles in front of the passages, rerankers. Nothing
   is ever compared by the number of passages, but by how much text must be read until the answer
   is found: twenty small passages cost a language model as much as five large ones.
3. The locked questions are opened once, for the best setup and the plain one, and the better
   one is built as an index over all documents.
"""
from __future__ import annotations

import json
import shlex
import time
from collections import Counter
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any, Callable, Iterable, Optional

import numpy as np

from .bm25 import BM25Index
from .chunking import Chunk, chunk_document, count_tokens, search_text
from .config import RagConfig
from .questions import Asked, QuestionError, from_model, from_people, read_file, save, shingles

SIZES = (125, 250, 500, 1000)
SEARCHES = {"both": "words and meaning", "words": "words only", "meaning": "meaning only"}
EMBEDDERS = ("Snowflake/snowflake-arctic-embed-s", "ibm-granite/granite-embedding-small-english-r2")
RERANKERS = (RagConfig().retrieval.reranker, "cross-encoder/ettin-reranker-32m-v1")
MANY_LANGUAGES = {"embedders": ("intfloat/multilingual-e5-small",),
                  "rerankers": ("cross-encoder/mmarco-mMiniLMv2-L12-H384-v1",)}
KEEP_Z = 2.0             # gain over plain in standard errors, on the questions for comparing
FOUND = 0.5              # share of the evidence that the passages must hold
FIRST = 500              # tokens; an answer within these gets the full score
SAMPLE = 1_000_000       # tokens of documents that setups are compared on
MIN_QUESTIONS = 20       # that know their place, for a study at all
FEW = 60                 # fewer questions from people than this are all kept for the locked test
BOOTSTRAPS = 2000


class StudyError(ValueError):
    pass


@dataclass(frozen=True)
class Setup:
    """What the study may choose. The defaults are those of plain ``mw rag index``."""
    size: int = RagConfig().chunking.chunk_size
    search: str = "both"
    embedder: Optional[str] = RagConfig().embedding.model
    titles: bool = False
    reranker: Optional[str] = RagConfig().retrieval.reranker

    @property
    def overlap(self) -> int:
        return self.size // 10

    def label(self) -> str:
        return ", ".join([f"passages of {self.size}", SEARCHES[self.search]]
                         + ([_short(self.embedder)] if self.search != "words" else [])
                         + (["titles in front"] if self.titles else [])
                         + [f"reranker {_short(self.reranker)}" if self.reranker else "no reranker"])

    def overrides(self, top_k: int) -> dict[str, Any]:
        """The same as settings of ``mw rag``."""
        out = {"chunking.chunk_size": self.size, "chunking.chunk_overlap": self.overlap,
               "retrieval.bm25": self.search != "meaning", "retrieval.dense": self.search != "words",
               "retrieval.reranker": self.reranker, "retrieval.top_k": top_k, "chunking.titles": self.titles}
        return {**out, "embedding.model": self.embedder} if self.search != "words" else out


def _short(name: Optional[str]) -> str:
    return str(name).rsplit("/", 1)[-1]


@dataclass
class StudySettings:
    documents: list[str] = field(default_factory=list)
    questions: Optional[str] = None         # a file with questions of people
    llm: str = "auto"                       # who writes questions when people wrote too few; none: nobody
    llm_url: Optional[str] = None
    local_only: bool = False
    write: int = 150                        # questions by the language model
    embedders: list[str] = field(default_factory=list)   # to try as well
    rerankers: list[str] = field(default_factory=list)
    languages: str = "auto"                 # auto | english | many
    read: Optional[int] = None              # tokens that the answering model reads (plain: 10 passages of 250)
    max_hours: float = 2.0
    device: str = "auto"
    seed: int = 0


def run_study(documents: Any, *, folder: Path | str, questions: Any = None, settings: Optional[StudySettings] = None,
              llm: Any = None, say: Callable[[str], None] = lambda text: None, **options: Any) -> dict[str, Any]:
    """Compare setups, open the locked questions once, and build the better index in ``folder``/index.
    ``questions`` is a file, or rows with question, quote, answer and source. ``options`` are the fields of
    ``StudySettings``. Returns the report (also report.json and report.md)."""
    s = settings or StudySettings(**options)
    s.documents = [str(documents)] if isinstance(documents, (str, Path)) else [str(d) for d in documents or s.documents]
    if isinstance(questions, (str, Path)):
        s.questions, questions = str(questions), None
    return _Study(s, questions, Path(folder), llm, say).run()


# ---- judging a setup --------------------------------------------------------------------------------------
class Bench:
    """Searches the documents with any setup, for a fixed list of questions, and keeps what it has computed:
    vectors per passage size and model, and the scores of rerankers."""

    def __init__(self, docs: list, questions: list[Asked], *, read: int, device: str = "auto") -> None:
        self.docs, self.questions, self.read, self.device = docs, questions, read, device
        self.wanted = [shingles(q.evidence) for q in questions]
        self._chunks: dict[tuple, list[Chunk]] = {}
        self._tokens: dict[tuple, np.ndarray] = {}
        self._words: dict[tuple, list[list[int]]] = {}
        self._meaning: dict[tuple, np.ndarray] = {}
        self._asked: dict[str, np.ndarray] = {}
        self._reranked: dict[tuple, dict[int, float]] = {}
        self._models: dict[str, Any] = {}
        self.vectors: dict[str, dict[str, np.ndarray]] = {}       # per model, by the text: reused for the index
        self.seconds: Counter = Counter()                         # per model, spent on passages
        self.done: Counter = Counter()                            # per model, passages

    # ---- passages ---------------------------------------------------------------------------------------
    def chunks(self, s: Setup) -> list[Chunk]:
        key = (s.size, s.titles)
        if key not in self._chunks:
            cfg = RagConfig().chunking
            cfg.chunk_size, cfg.chunk_overlap, cfg.titles = s.size, s.overlap, s.titles
            self._chunks[key] = [c for d in self.docs for c in chunk_document(d, cfg)]
            self._tokens[key] = np.array([count_tokens(c.text) for c in self._chunks[key]])
        return self._chunks[key]

    def top_k(self, s: Setup) -> int:
        """As many passages as fit in the text that the language model reads."""
        self.chunks(s)
        if s.size == Setup().size and self.read == plain_read():
            return RagConfig().retrieval.top_k
        usual = max(1.0, float(np.quantile(self._tokens[s.size, s.titles], 0.75)))
        return int(np.clip(round(self.read / usual), 1, RagConfig().retrieval.rerank_candidates))

    # ---- searching ----------------------------------------------------------------------------------------
    def ranked(self, s: Setup, who: Iterable[int]) -> dict[int, list[int]]:
        """For each of these questions the passages, best first, as ``Retriever`` orders them."""
        r = RagConfig().retrieval
        lists = []
        if s.search != "meaning":
            lists.append(self._by_words(s, r.candidates))
        if s.search != "words":
            lists.append(self._by_meaning(s, r.candidates))
        out = {}
        for i in who:
            fused: dict[int, float] = {}
            for ranking in lists:
                for rank, row in enumerate(ranking[i], 1):
                    fused[row] = fused.get(row, 0.0) + 1.0 / (r.rrf_k + rank)
            order = sorted(fused, key=lambda row: (-fused[row], row))
            if s.reranker and order:
                order = order[:r.rerank_candidates]
                got = self._rerank(s, i, order)
                order = sorted(order, key=lambda row: -got[row])
            out[i] = order
        return out

    def _by_words(self, s: Setup, n: int) -> list[list[int]]:
        key = (s.size, s.titles)
        if key not in self._words:
            index = BM25Index().fit([search_text(c) for c in self.chunks(s)])
            self._words[key] = [[row for row, _ in index.search(q.question, n)] for q in self.questions]
        return self._words[key]

    def _by_meaning(self, s: Setup, n: int) -> np.ndarray:
        key = (s.size, s.titles, s.embedder)
        if key not in self._meaning:
            texts = [search_text(c) for c in self.chunks(s)]
            known = self.vectors.setdefault(s.embedder, {})
            new = list(dict.fromkeys(t for t in texts if t not in known))
            t0 = time.time()
            known.update(zip(new, self.embedder(s.embedder).encode_documents(new)))
            self.seconds[s.embedder] += time.time() - t0
            self.done[s.embedder] += len(new)
            if s.embedder not in self._asked:
                self._asked[s.embedder] = np.asarray(
                    self.embedder(s.embedder).encode_queries([q.question for q in self.questions]), np.float32)
            passages, best = np.stack([known[t] for t in texts]), []
            for at in range(0, len(self.questions), 64):
                scores = self._asked[s.embedder][at:at + 64] @ passages.T
                best.append(np.argsort(-scores, axis=1, kind="stable")[:, :n])
            self._meaning[key] = np.concatenate(best)
        return self._meaning[key]

    def embedder(self, name: str):
        if name not in self._models:
            from .embedders import embedder_from_config

            cfg = RagConfig()
            cfg.embedding.model, cfg.embedding.device = name, self.device
            self._models[name] = embedder_from_config(cfg)
        return self._models[name]

    def _rerank(self, s: Setup, i: int, rows: list[int]) -> dict[int, float]:
        known = self._reranked.setdefault((s.reranker, s.size, s.titles, i), {})
        new = [row for row in rows if row not in known]
        if new:
            if s.reranker not in self._models:
                from .retrieval import Reranker

                self._models[s.reranker] = Reranker(s.reranker, self.device)
                self._models[s.reranker].score("a question", ["a passage"])        # loading is not counted
            t0 = time.time()
            got = self._models[s.reranker].score(self.questions[i].question, [search_text(self.chunks(s)[r]) for r in new])
            self.seconds[s.reranker] += time.time() - t0
            self.done[s.reranker] += len(new)
            known.update(zip(new, map(float, got)))
        return known

    # ---- scores ---------------------------------------------------------------------------------------------
    def until(self, s: Setup, who: Iterable[int]) -> np.ndarray:
        """How many tokens must be read, best passage first, until the answer has been seen; infinite when it is
        not among the passages that the language model gets."""
        k, chunks, out = self.top_k(s), self.chunks(s), []
        tokens = self._tokens[s.size, s.titles]
        for i, order in self.ranked(s, who).items():
            seen, read, at = set(), 0, float("inf")
            for row in order[:k]:
                read += int(tokens[row])
                if chunks[row].doc_id == self.questions[i].doc_id:
                    seen |= self.wanted[i] & shingles(chunks[row].text)
                    if len(seen) >= FOUND * len(self.wanted[i]):
                        at = read
                        break
            out.append(at)
        return np.array(out, float)

    def reads(self, s: Setup) -> int:
        """Tokens that the language model gets per question, usually."""
        self.chunks(s)
        return int(round(self.top_k(s) * float(self._tokens[s.size, s.titles].mean())))

    def wait(self, s: Setup) -> float:
        """Seconds per question that the reranker takes on this computer; the rest of a search hardly counts."""
        if not s.reranker or not self.done[s.reranker]:
            return 0.0
        return self.seconds[s.reranker] / self.done[s.reranker] * RagConfig().retrieval.rerank_candidates


def points(until: np.ndarray) -> np.ndarray:
    """1 when the answer stands within the first 500 tokens, 0.5 after 1,000, 0.2 after 2,500, 0 when it is not found."""
    return FIRST / np.maximum(FIRST, until)


def plain_read() -> int:
    cfg = RagConfig()
    return cfg.retrieval.top_k * cfg.chunking.chunk_size


def compare(new: np.ndarray, old: np.ndarray) -> dict[str, float]:
    d = new - old
    se = float(d.std(ddof=1)) / len(d) ** 0.5 if len(d) > 1 else 0.0
    return {"score": round(float(new.mean()), 4), "plain": round(float(old.mean()), 4),
            "gain": round(float(d.mean()), 4), "z": round(float(d.mean()) / se, 2) if se > 0 else 0.0}


# ---- the study ---------------------------------------------------------------------------------------------
class _Study:
    def __init__(self, s: StudySettings, rows: Optional[list[dict[str, Any]]], folder: Path, llm: Any, say) -> None:
        if not s.documents:
            raise StudyError("Name the documents: files or folders")
        if s.languages not in ("auto", "english", "many"):
            raise StudyError("languages must be auto, english or many")
        if folder.exists() and any(folder.iterdir()):
            raise StudyError(f"{folder} is not empty. Choose another folder")
        self.s, self.folder, self.llm, self.say, self.started = s, folder, llm, say, time.time()
        self.read = s.read or plain_read()
        if s.questions:
            try:
                rows = read_file(s.questions)
            except (OSError, ValueError) as exc:
                raise StudyError(str(exc)) from exc
        self.rows = rows or []

    # ---- documents and questions --------------------------------------------------------------------------
    def _documents(self) -> None:
        from .loaders import discover, parse_many

        cfg = RagConfig().documents
        try:
            files = discover(self.s.documents, cfg.extensions, cfg.exclude, cfg.recursive)
        except FileNotFoundError as exc:
            raise StudyError(str(exc)) from exc
        self.failed, docs, seen = {}, [], {}
        for path, doc, error in parse_many([str(f) for f in files], cfg.csv_rows_per_doc):
            if doc is None:
                self.failed[path] = error
                continue
            text = "\n".join(x.text for x in doc.sections)
            if not text.strip():
                self.failed[path] = "no text in it (a scan?)"
            elif text not in seen:                    # a copy of a file would make right passages look wrong
                seen[text] = doc
                docs.append(doc)
        if not docs:
            raise StudyError(f"No documents with text in {', '.join(self.s.documents)}")
        self.copies = len(files) - len(docs) - len(self.failed)
        self.docs, self.table = docs, _fingerprint(docs)
        self.tokens = {d.doc_id: sum(count_tokens(x.text) for x in d.sections) for d in docs}

    def _questions(self) -> None:
        """Which questions compare and which are locked away. Those of people are worth more: they show how people
        really ask. Few of them are all kept for the locked test, if a language model can write the others."""
        s, self.unknown, self.thrown = self.s, [], {}
        real: list[Asked] = []
        if self.rows:
            real, self.unknown = from_people(self.rows, self.docs)
            self.say(f"{len(real)} of {len(real) + len(self.unknown)} given questions can be judged"
                     + (f"; {len(self.unknown)} cannot, such as {self.unknown[0]['question'][:80]!r}: "
                        f"{self.unknown[0]['why']}" if self.unknown else ""))
        people = [q for q in real if q.by == "people"]
        written = [q for q in real if q.by == "model"]
        if len(people) < FEW and len(written) < MIN_QUESTIONS:
            written += self._write()
        self.llm = None
        if len(people) + len(written) < MIN_QUESTIONS:
            raise StudyError(f"Only {len(people) + len(written)} questions can be judged, and a study needs at least "
                             f"{MIN_QUESTIONS}. {self._more()}")
        if len(people) >= FEW:
            work, locked = _halves(people, s.seed)
            work += written
        elif len(people) >= MIN_QUESTIONS and len(written) >= MIN_QUESTIONS:
            work, locked = written, people
        else:
            work, locked = _halves(people + written, s.seed)
        self.work, self.locked = work, locked

    def _more(self) -> str:
        ways = "Give a file with the columns question and quote (the text that answers it) or answer: --questions FILE"
        return ways + (". Or let a language model write them: " + _hint() if self.no_model else "")

    def _write(self) -> list[Asked]:
        self.no_model = self.llm is None
        if self.llm is None and self.s.llm != "none":
            from ..agent.models import choose_llm

            try:
                self.llm = choose_llm(self.s.llm, url=self.s.llm_url, local_only=self.s.local_only, device=self.s.device)
            except (ValueError, ImportError) as exc:
                raise StudyError(str(exc)) from exc
            self.no_model = self.llm is None
        if self.llm is None:
            return []
        self.say(f"{self.llm.name} writes {self.s.write} questions about random places in the documents ...")
        t0 = time.time()
        try:
            out, self.thrown = from_model(self.llm, self.docs, self.s.write, seed=self.s.seed,
                                          seconds=self.s.max_hours * 1800, say=self.say)
        except QuestionError as exc:
            raise StudyError(str(exc)) from exc
        self.writer = self.llm.name
        self.llm.unload()                                       # its memory is needed for the search models
        self.seconds["questions"] = time.time() - t0
        self.log("questions", written=len(out), thrown=self.thrown)
        return out

    def _sample(self) -> list:
        """All documents, or in a large collection those with questions and others up to a million tokens."""
        if sum(self.tokens.values()) <= SAMPLE:
            return self.docs
        need = {q.doc_id for q in self.work + self.locked}
        rng = np.random.default_rng(self.s.seed)
        total = sum(self.tokens[d] for d in need)
        for i in rng.permutation(len(self.docs)):
            d = self.docs[i].doc_id
            if d not in need and total + self.tokens[d] <= SAMPLE:
                need.add(d)
                total += self.tokens[d]
        return [d for d in self.docs if d.doc_id in need]

    # ---- the steps --------------------------------------------------------------------------------------------
    def run(self) -> dict[str, Any]:
        self.seconds: dict[str, float] = {}
        self.writer, self.no_model = None, False
        self._documents()
        self.log("started", settings=asdict(self.s), documents=len(self.docs), tokens=sum(self.tokens.values()))
        self.say(f"{len(self.docs):,} documents, {sum(self.tokens.values()):,} words and marks")
        try:
            self._questions()
        except StudyError:                               # nothing was studied: the folder can be used again
            (self.folder / "log.jsonl").unlink()
            self.folder.rmdir()
            raise
        used = self._sample()
        self.many = self.s.languages == "many" or self.s.languages == "auto" and not self._english()
        save(self.folder / "questions.jsonl", self.work + self.locked)
        self.tested_before = self._earlier_tests()
        self._write_state()
        self.say(f"{len(self.locked)} questions are locked away until the end, {len(self.work)} compare the setups."
                 + (f" Setups are compared on {len(used):,} of the documents" if len(used) < len(self.docs) else ""))
        self.bench = Bench(used, self.work + self.locked, read=self.read, device=self.s.device)
        self.tried: dict[Setup, dict[str, Any]] = {}
        t0 = time.time()
        best = self._search()
        self.seconds["comparing"] = time.time() - t0

        self.say("Opening the locked questions, once ...")
        t0 = time.time()
        test = self._open({"plain": Setup(), **({"study": best} if best != Setup() else {})})
        self.seconds["test"] = time.time() - t0
        chosen = best if test.get("difference", 0) > 0 else Setup()
        self.say("Building the index over all documents ...")
        t0 = time.time()
        top_k = self.bench.top_k(chosen)
        self._build(chosen, top_k)
        self.seconds["index"] = time.time() - t0
        self.seconds["total"] = time.time() - self.started
        report = {
            "kind": "rag-study", "documents": self.s.documents, "files": len(self.docs), "copies": self.copies,
            "unreadable": self.failed, "tokens": sum(self.tokens.values()), "compared_on": len(used), "read": self.read,
            "questions": {
                "compare": _count(self.work), "locked": _count(self.locked), "writer": self.writer, "thrown_away": self.thrown,
                "without_place": self.unknown, "places": dict(Counter(q.place for q in self.work + self.locked))},
            "tested_before": self.tested_before, "experiments": list(self.tried.values()), "test": test,
            "verdict": _verdict(test, best != Setup(), _count(self.locked)),
            "delivered": "study" if chosen != Setup() else "plain", "setup": {**asdict(chosen), "top_k": top_k},
            "description": f"{chosen.label()}, {top_k} at a time", "settings": chosen.overrides(top_k),
            "index": str((self.folder / "index").resolve()),
            "commands": {"plain": self._command(Setup(), self.bench.top_k(Setup())), "delivered": self._command(chosen, top_k)},
            "seconds": {k: round(v, 1) for k, v in self.seconds.items()},
        }
        from .storage import atomic_write_json, atomic_write_text

        atomic_write_json(self.folder / "report.json", json.loads(json.dumps(report, default=str)))
        atomic_write_text(self.folder / "report.md", markdown(report))
        self.log("finished", verdict=report["verdict"], delivered=report["delivered"])
        return report

    def _english(self) -> bool:
        from ..agent.door import is_english

        some = self.docs[::max(1, len(self.docs) // 20)][:20]
        return is_english(" ".join(d.sections[0].text[:3000] for d in some))

    def _search(self) -> Setup:
        """From plain step by step: what each question costs grows from step to step, so the later ones start
        from what was best before."""
        who = range(len(self.work))
        plain, deadline = Setup(), self.started + 3600 * self.s.max_hours
        until: dict[Setup, np.ndarray] = {}

        def look(setups: Iterable[Setup]) -> None:
            for s in setups:
                if s in until or time.time() > deadline and s != plain:
                    if s not in until:
                        self.tried[s] = {**asdict(s), "label": s.label(), "verdict": "not measured: the time was up"}
                    continue
                try:
                    until[s] = self.bench.until(s, who)
                except (OSError, ValueError, RuntimeError, ImportError) as exc:
                    if s == plain:
                        raise
                    self.tried[s] = {**asdict(s), "label": s.label(),
                                     "verdict": f"failed: {(str(exc) or type(exc).__name__).splitlines()[0][:200]}"}
                    self.say(f"  {s.label()}: {self.tried[s]['verdict']}")
                    continue
                p = points(until[s])
                self.tried[s] = {**asdict(s), "label": s.label(), "found": round(float(np.isfinite(until[s]).mean()), 4),
                                 "score": round(float(p.mean()), 4), "top_k": self.bench.top_k(s),
                                 "seconds": round(self.bench.wait(s), 2)}
                self.log("tried", **self.tried[s])
                self.say(f"  {s.label():<90} score {p.mean():.3f}, found {np.isfinite(until[s]).mean():.0%}")

        def best(among: Iterable[Setup]) -> list[Setup]:
            return sorted((s for s in among if s in until), key=lambda s: -float(points(until[s]).mean()))

        more = MANY_LANGUAGES if self.many else {"embedders": EMBEDDERS, "rerankers": RERANKERS}
        embedders = list(dict.fromkeys([*more["embedders"], *self.s.embedders]))
        rerankers = [r for r in dict.fromkeys([*more["rerankers"], *self.s.rerankers]) if r != "none"]
        base = replace(plain, reranker=None)
        # How many words a written question shares with the text is a habit of its writer: one model's questions made
        # search by words look best, another's search by meaning, and people needed both. They may not choose.
        ways = list(SEARCHES) if 2 * _count(self.work)["people"] >= len(self.work) else ["both"]
        self.say(f"Plain mw rag, and passages of {', '.join(map(str, SIZES[:-1]))} and {SIZES[-1]:,}"
                 + (f" with {len(ways)} ways to search" if len(ways) > 1 else "") + " ...")
        look([plain])
        look(replace(base, size=n, search=how) for n in SIZES for how in ways)
        self.say("Other embedding models, and titles in front of the passages ...")
        top = best(s for s in until if not s.reranker)[0]
        dense = top if top.search != "words" else best(s for s in until if not s.reranker and s.search != "words")[0]
        look(replace(dense, embedder=e) for e in embedders)
        top = best(s for s in until if not s.reranker)[0]
        look([replace(top, titles=True)])
        top = best(s for s in until if not s.reranker)[0]
        if top.embedder != plain.embedder:               # the better model gets its chance with two more sizes
            order = dict.fromkeys(s.size for s in best(s for s in until if not s.reranker))
            look(replace(top, size=n) for n in [n for n in order if n != top.size][:2])
        self.say("Rerankers ...")
        # A reranker can turn the order of the sizes around: the best setup of every size gets its chance
        per_size = [best(s for s in until if not s.reranker and s.size == n)[:1] for n in SIZES]
        starts = best(s for b in per_size for s in b)[:3]
        look(replace(b, reranker=r) for r in rerankers for b in starts)
        first = best(until)[0]
        look([replace(first, search="both"), replace(first, titles=not first.titles)])

        for s, u in until.items():
            if s != plain:
                self.tried[s].update({k: v for k, v in compare(points(u), points(until[plain])).items() if k in ("gain", "z")})
        first = best(until)[0]
        for s in until:
            self.tried[s]["verdict"] = "the usual setup" if s == plain else "best" if s == first else ""
        if first == plain or self.tried[first]["z"] <= KEEP_Z:
            if first != plain:
                self.tried[first]["verdict"] = "best, but not clearly better than plain"
            return plain
        return first

    def _open(self, setups: dict[str, Setup]) -> dict[str, Any]:
        """Score each setup once on the locked questions, with 95% intervals by drawing questions again and again."""
        who = range(len(self.work), len(self.work) + len(self.locked))
        until = {name: self.bench.until(s, who) for name, s in setups.items()}
        rng = np.random.default_rng(self.s.seed)
        draws = rng.integers(0, len(self.locked), (BOOTSTRAPS, len(self.locked)))
        out: dict[str, Any] = {"questions": len(self.locked)}
        boots = {}
        for name, u in until.items():
            p, f = points(u), np.isfinite(u).astype(float)
            boots[name] = p[draws].mean(1)
            out[name] = {"score": float(p.mean()), "found": float(f.mean()), "interval": _interval(boots[name]),
                         "found_interval": _interval(f[draws].mean(1)), "setup": setups[name].label(),
                         "reads": self.bench.reads(setups[name]), "seconds": round(self.bench.wait(setups[name]), 2)}
            by = np.array([q.by for q in self.locked])
            for who_wrote in ("people", "model"):
                if len(set(by)) > 1:
                    out[name][f"score_{who_wrote}"] = float(p[by == who_wrote].mean())
        if "study" in until:
            out["difference"] = out["study"]["score"] - out["plain"]["score"]
            out["difference_interval"] = _interval(boots["study"] - boots["plain"])
        self.log("test", **out)
        return out

    def _build(self, s: Setup, top_k: int) -> None:
        from .index import RagIndex

        cfg = RagConfig()
        cfg.documents.paths = [str(Path(p).resolve()) if Path(p).exists() else p for p in self.s.documents]
        cfg.embedding.device = self.s.device
        cfg.update(s.overrides(top_k))
        known = self.bench.vectors.get(s.embedder) if s.search != "words" else None
        RagIndex.build(self.folder / "index", cfg, progress=lambda m: self.say(f"  {m}"), known=known)

    # ---- records ------------------------------------------------------------------------------------------------
    def _command(self, s: Setup, top_k: int) -> str:
        argv = ["mw", "rag", "index", *self.s.documents]
        plain = Setup()
        if (s.size, s.overlap) != (plain.size, plain.overlap):
            argv += ["--chunk-size", str(s.size), "--chunk-overlap", str(s.overlap)]
        argv += {"words": ["--no-dense"], "meaning": ["--no-bm25"], "both": []}[s.search]
        if s.search != "words" and s.embedder != plain.embedder:
            argv += ["--embedder", str(s.embedder)]
        if s.titles:
            argv += ["--titles"]
        if s.reranker != plain.reranker:
            argv += ["--reranker", s.reranker or "none"]
        if top_k != RagConfig().retrieval.top_k:
            argv += ["--top-k", str(top_k)]
        return " ".join(shlex.quote(a) for a in argv)

    def log(self, event: str, **data: Any) -> None:
        """One line of JSON per step, so that a UI can show the study live (AG-11)."""
        self.folder.mkdir(parents=True, exist_ok=True)
        with open(self.folder / "log.jsonl", "a", encoding="utf-8") as fh:
            fh.write(json.dumps({"time": round(time.time(), 1), "event": event, **data}, default=str, ensure_ascii=False) + "\n")

    def _write_state(self) -> None:
        from .storage import atomic_write_json

        atomic_write_json(self.folder / "rag-study.json", {
            "settings": asdict(self.s), "documents": self.table, "locked": sorted(q.question for q in self.locked),
            "tested_before": self.tested_before})

    def _earlier_tests(self) -> int:
        """Finished studies next to this one that opened some of the same locked questions (as AG-14)."""
        from .storage import read_json

        mine, n = {q.question for q in self.locked}, 0
        for path in self.folder.resolve().parent.glob("*/rag-study.json"):
            try:
                n += (path.parent / "report.json").exists() and bool(mine & set(read_json(path).get("locked") or []))
            except (OSError, ValueError, AttributeError, TypeError):
                continue
        return n


# ---- helpers ------------------------------------------------------------------------------------------------------
def _halves(questions: list[Asked], seed: int) -> tuple[list[Asked], list[Asked]]:
    """Two halves without a document in common, so that nothing learnt from one helps with the other. When a single
    document holds most questions, they are divided one by one."""
    rng = np.random.default_rng(seed)
    groups: dict[str, list[Asked]] = {}
    for q in questions:
        groups.setdefault(q.doc_id, []).append(q)
    order = [list(groups.values())[i] for i in rng.permutation(len(groups))]
    if max(map(len, order)) > len(questions) / 3:
        order = [[questions[i]] for i in rng.permutation(len(questions))]
    a: list[Asked] = []
    b: list[Asked] = []
    for g in sorted(order, key=len, reverse=True):
        (a if len(a) <= len(b) else b).extend(g)
    return a, b


def _count(questions: list[Asked]) -> dict[str, int]:
    c = Counter(q.by for q in questions)
    return {"people": c["people"], "model": c["model"]}


def _interval(values: np.ndarray) -> list[float]:
    return [float(q) for q in np.quantile(values, (.025, .975))]


def _fingerprint(docs: list) -> str:
    import hashlib

    h = hashlib.sha256()
    for text in sorted(hashlib.sha256("\n".join(s.text for s in d.sections).encode()).hexdigest() for d in docs):
        h.update(text.encode())
    return h.hexdigest()[:20]


def _hint() -> str:
    from ..agent.models import HINT

    return HINT.replace("For ideas from a language model, start", "start")


def _who(c: dict[str, int], writer: Optional[str] = None) -> str:
    parts = ([f"{c['people']} by people"] if c["people"] else []) + (
        [f"{c['model']} by {writer or 'a language model'}"] if c["model"] else [])
    return " and ".join(parts)


def _verdict(test: dict[str, Any], changed: bool, locked: dict[str, int]) -> str:
    if not changed:
        return ("No setup was clearly better than the usual one for these documents, so you get plain mw rag, now with a "
                "score that you can trust.")
    low, high = test["difference_interval"]
    if low > 0:
        return "The study helped: its setup finds answers earlier than plain mw rag on the locked questions."
    if high < 0:
        return "The study's setup is worse on the locked questions, so you get plain mw rag."
    got = "the study's setup" if test["difference"] > 0 else "plain mw rag"
    return f"No clear difference from plain mw rag on the {sum(locked.values())} locked questions. You get {got}: it scored slightly better."


NAMES = {"study": "The study's setup", "plain": "Plain `mw rag`"}
SCORE = ("The score is 1 when the answer stands in the first 500 tokens (words and marks) that the language model would read, "
         "0.5 when 1,000 must be read, and 0 when the answer is not among the passages at all.")


def _notes(r: dict[str, Any]) -> list[str]:
    q, out = r["questions"], []
    if q["locked"]["model"] and not q["locked"]["people"]:
        out.append("All locked questions were written by a language model. Those are easier to find than the questions of "
                   "people, so expect less in real use. 20 or more real questions make the test better.")
    if sum(q["locked"].values()) < 50:
        out.append(f"{sum(q['locked'].values())} locked questions are few: only large differences can show.")
    if r["compared_on"] < r["files"]:
        out.append(f"Setups were compared on {r['compared_on']:,} of {r['files']:,} documents. Among all of them the answer "
                   "is harder to find; the comparison stays fair.")
    if r["tested_before"]:
        n = r["tested_before"]
        out.append(f"Some of these locked questions were already opened in {n} earlier stud{'y' if n == 1 else 'ies'} in the "
                   "same folder. If their reports led to this one, the scores may be a little too good.")
    return out


def summary(r: dict[str, Any]) -> list[str]:
    """A few lines for the terminal."""
    t = r["test"]
    out = [r["verdict"], f"{t['questions']} locked questions ({_who(r['questions']['locked'], r['questions']['writer'])}):"]
    for name, text in NAMES.items():
        if name in t:
            x = t[name]
            low, high = x["interval"]
            out.append(f"  {text.replace('`', ''):<20} score {x['score']:.3f} (95%: {low:.3f} to {high:.3f}), answer found for "
                       f"{x['found']:.0%}" + (f", {x['seconds']:.1f} s per search" if x["seconds"] >= .1 else ""))
    if "difference" in t:
        low, high = t["difference_interval"]
        out.append(f"  {'gain':<20} {t['difference']:+.3f} (95%: {low:+.3f} to {high:+.3f})")
    return out + [f"Setup: {r['description']}"] + _notes(r)


def markdown(r: dict[str, Any]) -> str:
    t, q = r["test"], r["questions"]
    out = [f"# Study: search in {', '.join(Path(d).name or d for d in r['documents'][:5])}", "", f"**{r['verdict']}**", "",
           "## Questions", "",
           f"- {sum(q['compare'].values())} to compare setups: {_who(q['compare'], q['writer'])}.",
           f"- {sum(q['locked'].values())} locked away and opened once: {_who(q['locked'], q['writer'])}."]
    if q["places"].get("similar") or q["places"].get("answer"):
        n = q["places"].get("similar", 0) + q["places"].get("answer", 0)
        out.append(f"- For {n} the place in the documents was worked out from the answer. `questions.jsonl` shows it.")
    out += ["", "## The locked questions", "", SCORE, "", "| | Score | 95% interval | Answer found | Tokens to read | Seconds per search |",
            "|---|---|---|---|---|---|"]
    for name, text in NAMES.items():
        if name in t:
            x = t[name]
            out.append(f"| {text}: {x['setup']} | {x['score']:.3f} | {x['interval'][0]:.3f} to {x['interval'][1]:.3f} | "
                       f"{x['found']:.0%} | {x['reads']:,} | {x['seconds']:.1f} |")
    if "difference" in t:
        low, high = t["difference_interval"]
        out += ["", f"Gain: {t['difference']:+.3f} (95% interval {low:+.3f} to {high:+.3f})."]
    for note in _notes(r):
        out += ["", note]
    out += ["", f"The index over all documents (`{r['index']}`) has this setup: {r['description']}.", "",
            "## Every setup that was tried", "",
            f"On the questions for comparing. Each setup gives the language model about {r['read']:,} tokens to read. The best "
            "one replaces plain `mw rag` only if its gain is clearly larger than luck.", "",
            "| Setup | Score | Answer found | Gain over plain | |", "|---|---|---|---|---|"]
    for e in sorted(r["experiments"], key=lambda e: -e.get("score", -1)):
        out.append(f"| {e['label']} | " + (f"{e['score']:.3f} | {e['found']:.0%} | " if "score" in e else "| | ")
                   + (f"{e['gain']:+.3f}" if "gain" in e else "") + f" | {e['verdict']} |")
    if q["without_place"]:
        out += ["", "## Questions that could not be judged", ""] + [f"- {x['question']}: {x['why']}" for x in q["without_place"][:50]]
    if r["unreadable"]:
        out += ["", "## Files without text", ""] + [f"- {k}: {v}" for k, v in list(r["unreadable"].items())[:50]]
    out += ["", "## Repeat it", "", "```bash", *dict.fromkeys(r["commands"].values()), "```", ""]
    return "\n".join(out)
