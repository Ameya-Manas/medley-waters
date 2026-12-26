"""A study: experiments on one table under fixed rules (SPEC AG).

Whoever has the ideas (a language model, a person, a fixed plan) only proposes changes from
a short menu. This module decides what counts:

- the data check comes first, and its open questions get a careful answer (AG-1, AG-2);
- a fifth of the rows is locked away and used once, at the end (AG-3);
- every idea is measured on the same folds, and kept only when its gain is clearly larger
  than luck: the spread over rows, and what shuffled columns do (AG-5, AG-6);
- plain ``mw train`` gets the same time and is measured on the same locked rows (AG-7).
"""
from __future__ import annotations

import json
import shlex
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np
import pandas as pd

KEEP_Z = 2.0             # gain in standard errors
PLACEBOS = 8             # shuffled columns that show how much any new column moves the score
MAX_ROWS = 20_000        # rows used to compare ideas
SLOW_ROWS = 5_000        # kernel models are not offered above this
FOLDS = 5
TIME_BLOCKS = 40         # neighbouring rows in time count as one observation
MIN_ROWS = 100
BOOTSTRAPS = 400
MIN_TUNE_SECONDS = 20
ACTIONS = ("add_column", "drop_columns", "try_algorithm", "tune")


class StudyError(ValueError):
    pass


class OpenQuestions(StudyError):
    """The data check has questions that only the user can answer, and nobody has yet (AG-13)."""

    def __init__(self, questions: list[dict[str, Any]]) -> None:
        self.questions = questions
        super().__init__("The data check has open questions: " + " ".join(
            f"[{q['id']}] {q['question']}" for q in questions))


@dataclass
class StudySettings:
    target: str
    task: str = "auto"
    metric: Optional[str] = None
    goal: str = ""
    data: str = "DATA"                 # shown in the commands of the report
    drop: list[str] = field(default_factory=list)
    keep: list[str] = field(default_factory=list)  # columns the user says are known in time
    group_col: Optional[str] = None
    time_col: Optional[str] = None
    id_columns: Optional[list[str]] = None
    column_types: Optional[dict[str, str]] = None
    test_size: float = 0.2
    max_hours: float = 1.0
    max_batches: int = 5
    batch_size: int = 8
    patience: int = 2                  # batches in a row without a kept idea
    neural: Optional[str] = None
    device: str = "auto"
    seed: int = 0


class Study:
    """Prepare with ``Study(...)``, propose with ``try_batch``, end with ``finish``."""

    def __init__(self, df: pd.DataFrame, settings: StudySettings, folder: Path | str, *,
                 ask: Optional[Callable[[dict], Optional[bool]]] = None,
                 say: Callable[[str], None] = lambda text: None, resume: bool = False,
                 answers: Optional[dict[str, Optional[bool]]] = None, careful: bool = False,
                 answered_by: str = "you") -> None:
        """``ask`` is called with each open question of the data check. Or give ``answers``, by the
        id of the question (True, False, or None for "not known"): a question without an entry
        stops the study with ``OpenQuestions`` before anything is tried, unless ``careful``: then it
        gets the careful choice, which the report shows."""
        self.s, self.folder, self.say = settings, Path(folder), say
        self.started = time.time()
        self.state: dict[str, Any] = {"drop": [], "formulas": {}, "also": [], "tune": False}
        self.tried: list[dict[str, Any]] = []
        self.spent = 0.0          # seconds of an earlier, interrupted run
        self.batches = self.dry = 0
        self.report: Optional[dict[str, Any]] = None
        self.ended = False        # the final test was started: no more ideas
        self.answers, self.careful, self.answered_by = answers, careful, answered_by
        if self.folder.exists() and any(self.folder.iterdir()) and not resume:
            raise StudyError(f"{self.folder} is not empty. Choose another folder, or continue it with --resume")
        self.folder.mkdir(parents=True, exist_ok=True)
        saved = self._read_state() if resume else None
        try:
            self._prepare(df, ask, saved)
        except OpenQuestions:  # nothing was started, so nothing is left behind
            (self.folder / "log.jsonl").unlink(missing_ok=True)
            if not any(self.folder.iterdir()):
                self.folder.rmdir()
            raise

    # ---- before the first idea -----------------------------------------------------------
    def _prepare(self, df: pd.DataFrame, ask, saved: Optional[dict]) -> None:
        from ..core import Paradigm
        from ..core.targets import infer_task, profile_regression_target
        from ..data.checks import check_data
        from ..ray_backend.metrics import DEFAULT_METRIC, extra_metrics
        from ..ray_backend.train import check_metric, resolve_target_transform

        s = self.s
        df = df.copy(deep=False)
        df.columns = [str(c) for c in df.columns]
        if s.target not in df.columns:
            raise StudyError(f"There is no column {s.target!r}. Columns: {', '.join(df.columns)}")
        for c in [*s.drop, *s.keep, s.group_col, s.time_col]:
            if c is not None and c not in df.columns:
                raise StudyError(f"There is no column {c!r}")
        if s.group_col and s.time_col:
            raise StudyError("Choose either a group column or a time column")
        df = df[df[s.target].notna()].reset_index(drop=True)
        if len(df) < MIN_ROWS:
            raise StudyError(f"Only {len(df)} rows have an answer; a study needs at least {MIN_ROWS}")
        task = infer_task(df[s.target]) if s.task == "auto" else s.task
        self.paradigm = Paradigm.parse(task)
        self.y = df[s.target]
        self.profile = profile_regression_target(self.y) if task == "regression" else None
        self.metric = s.metric or DEFAULT_METRIC[self.paradigm]
        check_metric(self.paradigm, self.metric, self.profile, self.y)
        self.extra = extra_metrics(self.paradigm, self.profile, self.metric)
        self.transform = resolve_target_transform(self.paradigm, "auto", self.metric, self.profile)

        self.log("continued" if saved else "started", settings=asdict(s), rows=len(df))
        self.table = _fingerprint(df)
        self.tested_before = saved.get("tested_before", 0) if saved else self._earlier_tests()
        self.check = (saved or {}).get("check") or check_data(
            df.drop(columns=s.drop), s.target, task=task, id_columns=s.id_columns,
            group_col=s.group_col if s.group_col not in s.drop else None,
            time_col=s.time_col if s.time_col not in s.drop else None,
            column_types=s.column_types, random_state=s.seed)
        if saved:
            self.decisions, self.split = saved["decisions"], saved["split"]
        else:
            self.decisions, self.split = self._decide(df, ask)
        self.removed = list(dict.fromkeys(s.drop + [c for d in self.decisions for c in d.get("drop", [])]))
        self.X = df.drop(columns=[s.target] + self.removed)
        if self.X.shape[1] == 0:
            raise StudyError("No columns are left to learn from")
        self.fingerprint = _fingerprint(pd.concat([self.X, self.y], axis=1))
        if saved and saved["fingerprint"] != self.fingerprint:
            raise StudyError(f"{self.folder} was started with other data")

        self._lock_test(df)
        self._reference()
        if saved:
            for k in ("state", "tried", "batches", "dry", "spent"):
                setattr(self, k, saved[k])
            self.ended = saved.get("ended", False)
        base = self._saved_base(saved) if saved else None
        self.base = self._losses([self.state])[0] if base is None else base
        if isinstance(self.base, str):
            raise StudyError(f"The table cannot be learned: {self.base}")
        self.noise = saved["noise"] if saved else self._placebo_noise()
        self._save_state()

    def _earlier_tests(self) -> int:
        """Finished studies of the same table next to this one. Whoever has read their reports knows
        something about the locked rows, so the new test is no longer quite unseen (AG-14)."""
        from ..rag.storage import read_json

        n = 0
        for path in self.folder.resolve().parent.glob("*/study.json"):
            try:
                n += (path.parent / "report.json").exists() and read_json(path).get("table") == self.table
            except (OSError, ValueError, AttributeError):
                continue
        return n

    def _saved_base(self, saved: dict) -> Optional[np.ndarray]:
        """The losses that ideas are compared with, unless a crash left an older file."""
        try:
            base = np.load(self.folder / "base.npy", allow_pickle=False)
        except (OSError, ValueError):
            return None
        same = len(base) == len(self.y_ideas) and saved.get("base") == float(np.nanmean(base))
        return base if same else None

    def _placebo_noise(self) -> float:
        """Standard deviation of the gain (mean loss per row) of columns that mean nothing."""
        names = self._placebos
        states = [{**self.state, "hide": [c for c in names if c != name]} for name in names]
        gains = [float(np.nanmean(self.base - x)) for x in self._losses(states) if not isinstance(x, str)]
        noise = float(np.std(gains, ddof=1)) if len(gains) > 2 else 0.0
        self.log("placebos", gains=gains, noise=noise)
        return noise

    def _decide(self, df: pd.DataFrame, ask) -> tuple[list[dict], dict]:
        """An answer for every warning of the data check: the user's, or else the careful one."""
        s, out = self.s, []
        if self.answers is not None:
            questions = self._questions()
            unknown = set(self.answers) - {q["id"] for q in questions}
            if unknown:
                raise StudyError(f"There is no question {', '.join(sorted(unknown))}. Questions: "
                                 + (", ".join(q["id"] for q in questions) or "none"))
            left = [q for q in questions if q["id"] not in self.answers]
            if left and not self.careful:
                raise OpenQuestions(left)
        split = {"group_col": s.group_col, "time_col": s.time_col, "copies": False}
        chosen = bool(s.group_col or s.time_col)
        for f in self.check["findings"]:
            if f["level"] != "warning":
                continue
            d: dict[str, Any] = {"finding": f["message"], "question": f["question"], "columns": f["columns"]}
            if f["kind"] == "copies":
                split["copies"] = True
                d.update(action="copies of a row stay on the same side of every split", by="rule")
                out.append(d)
                continue
            if f["kind"] in ("groups", "time"):
                if chosen:
                    continue
                answer, by = self._answer(f, ask)
                if answer is not False:  # the careful choice: yes, the future or new people
                    key = "group_col" if f["kind"] == "groups" else "time_col"
                    if split["time_col"]:
                        continue
                    split["group_col"] = None
                    split[key] = f["columns"][0]
                    d["action"] = (f"tested on new values of {f['columns'][0]}" if key == "group_col" else
                                   f"tested on later rows ({f['columns'][0]})")
                    if key == "group_col":
                        d["drop"] = f["columns"]
                else:
                    d["action"] = "split at random"
                out.append({**d, "by": by})
                continue
            known = set(s.keep)
            if f["columns"] and set(f["columns"]) <= known:
                answer, by = True, "you"
            else:
                answer, by = self._answer(f, ask) if f["question"] else (None, "rule")
            columns = [c for c in f["columns"] if c not in known]
            if answer:
                d["action"] = f"kept {', '.join(f['columns'])}"
            else:
                d.update(action=f"left out {', '.join(columns)}", drop=columns)
            out.append({**d, "by": by})
        for d in out:
            if split["time_col"] and d["action"].startswith("tested on new values"):
                d["action"] = f"{d['columns'][0]} left out; rows are tested by time instead"
        for d in out:
            self.log("decision", **d)
        return out, split

    def _questions(self) -> list[dict[str, Any]]:
        """The questions that ``_decide`` will put to the user, with what each answer means."""
        out, chosen = [], bool(self.s.group_col or self.s.time_col)
        for f in self.check["findings"]:
            split = f["kind"] in ("groups", "time")
            if f["level"] != "warning" or f["kind"] == "copies" or not f["question"] or (split and chosen) or \
                    (not split and set(f["columns"]) <= set(self.s.keep)):
                continue
            names = ", ".join(f["columns"])
            yes, no = {"groups": (f"test on new values of {names}", "split the rows at random"),
                       "time": (f"test on later rows, by {names}", "split the rows at random"),
                       }.get(f["kind"], (f"keep {names}", f"leave out {names}"))
            out.append({"id": f"{f['kind']}:{f['columns'][0]}", "finding": f["message"], "question": f["question"],
                        "yes": yes, "no": no, "not_known": yes if split else no})
        return out

    def _answer(self, finding: dict, ask) -> tuple[Optional[bool], str]:
        if self.answers is not None:
            answer = self.answers.get(f"{finding['kind']}:{finding['columns'][0]}")
        else:
            answer = ask(finding) if ask else None
        return answer, self.answered_by if answer is not None else "assumed"

    def _lock_test(self, df: pd.DataFrame) -> None:
        """The locked fifth: by time, by group, with copies together, or at random."""
        from ..ray_backend.validation import make_splits, time_holdout, times_from

        s, sp = self.s, self.split
        self.times = times_from(df, sp["time_col"])
        self.groups = None
        if sp["group_col"]:
            g = df[sp["group_col"]]
            self.groups = pd.factorize(g.astype(object).where(g.notna(), "(missing)").astype(str))[0]
        elif sp["copies"] and self.times is None:
            from ..data import detect_id_columns

            same = df.drop(columns=[c for c in detect_id_columns(df) if c != s.target]).astype(str)
            self.groups = pd.factorize(pd.util.hash_pandas_object(same, index=False))[0]
        if self.times is not None:
            work, test = time_holdout(self.paradigm, self.y, self.times, s.test_size)
        else:
            n = max(2, round(1 / s.test_size))
            work, test = make_splits(self.paradigm, self.y, n, _shuffled(self.groups, s.seed),
                                     random_state=s.seed)[0]
        self.work, self._test = np.asarray(work), np.asarray(test)
        # The columns shown to whoever has the ideas come from the working rows only
        self.X_work = self.X.iloc[self.work].reset_index(drop=True)
        self.y_work = self.y.iloc[self.work].reset_index(drop=True)
        self.log("locked", rows=len(self._test), work_rows=len(self.work),
                 by=("time: " + sp["time_col"]) if sp["time_col"] else ("group: " + sp["group_col"])
                 if sp["group_col"] else "copies together" if self.groups is not None else "random")

    def _part(self, values: Optional[np.ndarray], rows: np.ndarray) -> Optional[np.ndarray]:
        return None if values is None else np.asarray(values)[rows]

    def _reference(self) -> None:
        """One quick tree model on fixed folds compares the ideas."""
        import ray

        from ..core import REGISTRY
        from ..core.targets import TargetEncoder
        from ..data import detect_id_columns
        from ..ray_backend.auto import TREE_REFERENCES
        from ..ray_backend.train import text_build_opts
        from ..ray_backend.validation import make_splits, make_time_splits

        s = self.s
        available = {a.name for a in REGISTRY.list(self.paradigm, available_only=True)}
        self.reference = next(n for n in TREE_REFERENCES if n in available)
        self.ids = [c for c in (s.id_columns if s.id_columns is not None else detect_id_columns(self.X_work))
                    if c in self.X_work.columns]
        n = len(self.X_work)
        rows = np.arange(n) if n <= MAX_ROWS else np.sort(
            np.random.default_rng(s.seed).choice(n, MAX_ROWS, replace=False))
        self.X_ideas, self.y_ideas = self.X_work.iloc[rows].reset_index(drop=True), self.y_work.iloc[rows]
        self.y_ideas = self.y_ideas.reset_index(drop=True)
        times, groups = (self._part(self._part(v, self.work), rows) for v in (self.times, self.groups))
        self.other_folds = None  # there is only one order of time
        if times is not None:
            for folds in (FOLDS, 3, 2):
                try:
                    self.folds = make_time_splits(self.paradigm, self.y_ideas, times, folds)
                    break
                except ValueError:
                    if folds == 2:
                        raise
            order = np.argsort(np.argsort(times, kind="stable"), kind="stable")
            self.units = order * TIME_BLOCKS // len(order)
        else:
            self.folds = make_splits(self.paradigm, self.y_ideas, FOLDS, groups, random_state=s.seed)
            self.other_folds = make_splits(self.paradigm, self.y_ideas, FOLDS, _shuffled(groups, s.seed + 1),
                                           random_state=s.seed + 1)
            self.units = groups if groups is not None else np.arange(len(rows))
        self.encoder = TargetEncoder().fit(self.y, self.paradigm.value)
        self.build_opts = {"device": "cpu", "column_types": s.column_types, "id_columns": self.ids,
                           "target_transform": self.transform,
                           **text_build_opts(self.X_ideas, "tfidf", None, s.column_types)}
        # Shuffled copies of real columns: they mean nothing, but a model with one more column is
        # another model. How much its error moves is the luck that every idea has too.
        rng = np.random.default_rng(s.seed)
        columns = [c for c in self.X_ideas.columns if c not in self.ids and self.X_ideas[c].nunique() > 1]
        picks = rng.permutation(columns * (PLACEBOS // max(len(columns), 1) + 1))[:PLACEBOS] if columns else []
        self._placebos = [f"shuffled {i} {c}" for i, c in enumerate(picks)]
        shuffled = {name: self.X_ideas[c].iloc[rng.permutation(len(self.X_ideas))].reset_index(drop=True)
                    for name, c in zip(self._placebos, picks)}
        self._refs = (ray.put(pd.concat([self.X_ideas, pd.DataFrame(shuffled)], axis=1)), ray.put(self.y_ideas))
        self.noise = 0.0

    # ---- measuring ----------------------------------------------------------------------------
    def _losses(self, states: list[dict], algorithm: Optional[str] = None,
                folds: Optional[list] = None) -> list[np.ndarray | str]:
        """The loss of every row, predicted by a model that did not see it, for each state;
        or the error message. All states run side by side on the same folds."""
        import ray

        from ..core import REGISTRY

        spec = REGISTRY.get(self.paradigm, algorithm or self.reference)
        loss = "absolute" if self.metric == "mae" else "squared"
        jobs = [[_fold_loss.remote(spec, self.build_opts, *self._refs, self.encoder,
                                   st["drop"] + st.get("hide", self._placebos), st["formulas"],
                                   tr, va, loss) for tr, va in folds or self.folds] for st in states]
        out: list[np.ndarray | str] = []
        for parts in jobs:
            row_loss = np.full(len(self.y_ideas), np.nan)
            try:
                for (_, va), values in zip(folds or self.folds, ray.get(parts)):
                    row_loss[va] = values
                out.append(row_loss)
            except Exception as exc:
                cause = getattr(exc, "cause", None) or exc
                out.append(str(cause).strip().splitlines()[-1][:200])
        return out

    def score(self, losses: np.ndarray) -> float:
        """Error of the reference model: root mean squared error, mean absolute error or log loss."""
        mean = float(np.nanmean(losses))
        return mean ** 0.5 if self.paradigm.value == "regression" and self.metric != "mae" else mean

    def _confirm(self, state: dict, loss: np.ndarray) -> bool:
        """Measure a promising table once more, on other folds. Part of a gain is luck with the
        folds, and the best of eight ideas has more luck than most."""
        if self.other_folds is None:  # by time: it must help in the latest part too
            latest = self.folds[-1][1]
            return bool((self.base - loss)[latest].mean() > 0)
        old, new = self._losses([self.state, state], folds=self.other_folds)
        if isinstance(old, str) or isinstance(new, str):
            return False
        return gain_z((self.base + old) / 2, (loss + new) / 2, self.units, self.noise) > KEEP_Z \
            and gain_z(old, new, self.units, self.noise) > KEEP_Z / 2

    def _compare(self, new: np.ndarray) -> dict[str, float]:
        z = gain_z(self.base, new, self.units, self.noise)
        return {"gain_pct": round(100 * (1 - self.score(new) / max(self.score(self.base), 1e-12)), 2), "z": round(z, 2)}

    # ---- ideas -----------------------------------------------------------------------------------
    @property
    def columns(self) -> list[str]:
        """Columns that an idea may use now."""
        return [c for c in self.X_work.columns if c not in self.state["drop"]] + list(self.state["formulas"])

    @property
    def algorithms(self) -> list[str]:
        """What ``try_algorithm`` may add: neither what ``mw train`` compares by itself nor what
        would take minutes at this size."""
        from ..core import REGISTRY
        from ..ray_backend.auto import SHORTLIST, loss_candidates

        known = {a.name for a in REGISTRY.list(self.paradigm, available_only=True)}
        slow = {"svc", "svr"} if len(self.X_ideas) > SLOW_ROWS else set()
        return sorted(known - slow - {"text_transformer", "tabicl", "tabm"} - set(SHORTLIST[self.paradigm])
                      - set(loss_candidates(self.profile)))

    def seconds(self) -> float:
        return self.spent + time.time() - self.started

    def over(self) -> Optional[str]:
        """Why no further batch may start, or None (AG-8)."""
        if self.ended:
            return "the final test was already started"
        if self.batches >= self.s.max_batches:
            return f"{self.batches} batches were tried"
        if self.dry >= self.s.patience:
            return f"{self.dry} batches in a row brought nothing"
        if self.seconds() > 0.3 * 3600 * self.s.max_hours:  # the rest is for the two final trainings
            return "the time for ideas is used up"
        return None

    def view(self, share_examples: bool = False) -> dict[str, Any]:
        """The study as someone with ideas needs to see it: never anything about the locked rows
        but their number (AG-13)."""
        from .ideas import describe_table

        sp = self.split
        return {
            "study": str(self.folder), "goal": self.s.goal, "target": self.s.target, "task": self.paradigm.value,
            "metric": self.metric, "table": describe_table(self, share_examples),
            "decisions": [{k: d[k] for k in ("finding", "action", "by")} for d in self.decisions],
            "left_out": self.removed, "tested_before": self.tested_before,
            "locked": {"rows": len(self._test), "split": f"latest rows by {sp['time_col']}" if sp["time_col"]
                       else f"whole groups of {sp['group_col']}" if sp["group_col"] else "at random"},
            "algorithms": self.algorithms, "kept": self.state, "tried": [outcome(r) for r in self.tried],
            "left": {"batches": max(0, self.s.max_batches - self.batches), "ideas_per_batch": self.s.batch_size,
                     "seconds": max(0, round(0.3 * 3600 * self.s.max_hours - self.seconds())), "over": self.over()}}

    def try_batch(self, actions: list[dict[str, Any]], source: str = "agent") -> list[dict[str, Any]]:
        """Measure up to ``batch_size`` proposals and keep those that clearly help."""
        if self.ended:
            raise StudyError("The final test was already started, so no more ideas can be tried")
        results, runnable = [], []
        for action in actions[: self.s.batch_size]:
            action = dict(action) if isinstance(action, dict) else action
            r: dict[str, Any] = {"batch": self.batches + 1, "source": source, "action": action, "label": _label(action)}
            results.append(r)
            try:
                kind, change = self._validate(action, [x["action"] for _, x, _ in runnable])
            except StudyError as exc:
                r.update(verdict="invalid", note=str(exc))
                continue
            r["label"] = _label(action)
            if kind == "tune":
                self.state["tune"] = True
                r.update(verdict="noted", note="the final models are tuned for longer")
            else:
                runnable.append((kind, r, change))
        changes = [x for x in runnable if x[0] == "change"]
        for (_, r, _), loss in zip(changes, self._losses([_merge(self.state, c) for *_, c in changes])):
            r["_loss"] = loss
        for kind, r, name in runnable:
            if kind == "algorithm":
                loss = self._losses([self.state], algorithm=name)[0]
                if isinstance(loss, str):
                    r.update(verdict="invalid", note=loss)
                    continue
                r.update(self._compare(loss))
                r["verdict"] = "added to the final comparison" if r["z"] > -KEEP_Z else "clearly worse"
                if r["z"] > -KEEP_Z and name not in self.state["also"]:
                    self.state["also"].append(name)
        promising = []
        for _, r, change in changes:
            loss = r.pop("_loss")
            if isinstance(loss, str):
                r.update(verdict="invalid", note=loss)
                continue
            r.update(self._compare(loss))
            r["verdict"] = "clearly worse" if r["z"] < -KEEP_Z else "no clear change"
            if r["z"] > KEEP_Z:
                promising.append((r, change, loss))
        promising.sort(key=lambda p: -p[0]["gain_pct"])
        kept = 0
        for i, (r, change, loss) in enumerate(promising):
            merged = _merge(self.state, change)
            if i:  # measured again on top of what was kept just before
                loss = self._losses([merged])[0]
                if isinstance(loss, str):
                    r.update(verdict="invalid", note=loss)
                    continue
                again = self._compare(loss)
                if again["z"] <= KEEP_Z:
                    r.update(verdict="no clear change", note="helps alone, but not on top of the better idea")
                    continue
                r.update(again)
            if not self._confirm(merged, loss):
                r.update(verdict="no clear change", note="not confirmed on "
                         + ("the latest rows" if self.other_folds is None else "other folds"))
                continue
            self.state, self.base = merged, loss
            r["verdict"] = "kept"
            kept += 1
        self.batches += 1
        self.dry = 0 if kept else self.dry + 1
        for r in results:
            self.log("experiment", **r, command=self.command(r["action"]) if r["verdict"] != "invalid" else None)
        self.tried += results
        self._save_state()
        return results

    def _validate(self, action: Any, same_batch: list[dict]) -> tuple[str, Any]:
        from ..core import REGISTRY
        from ..data.formulas import FormulaError, learn_formulas

        if not isinstance(action, dict) or action.get("do") not in ACTIONS:
            raise StudyError(f"unknown action; use one of {', '.join(ACTIONS)}")
        do, key = action["do"], _key(action)
        if any(_key(t["action"]) == key for t in self.tried) or any(_key(a) == key for a in same_batch):
            raise StudyError("already tried")
        if do == "tune":
            return do, None
        if do == "try_algorithm":
            name = str(action.get("name") or "")
            if name not in self.algorithms:
                if name in {a.name for a in REGISTRY.list(self.paradigm)}:
                    raise StudyError(f"{name} is in the final comparison anyway, or too slow here")
                raise StudyError(f"unknown algorithm {name!r}; options: {', '.join(self.algorithms)}")
            return "algorithm", name
        if do == "drop_columns":
            cols = action.get("columns")
            cols = [cols] if isinstance(cols, str) else cols
            if not isinstance(cols, list) or not cols:
                raise StudyError("name at least one column")
            for c in cols:
                if c not in self.X_work.columns or c in self.state["drop"]:
                    raise StudyError(f"there is no column {c!r}")
                for name, f in self.state["formulas"].items():
                    if c in self._formula_columns(name):
                        raise StudyError(f"{c} is needed for the column {name}")
            if len(self.state["drop"]) + len(set(cols)) >= self.X_work.shape[1]:
                raise StudyError("no columns would be left")
            return "change", {"drop": list(dict.fromkeys(cols))}
        name, text = str(action.get("name") or "").strip(), str(action.get("formula") or "")
        text = self._spell_out(text, [t["action"] for t in self.tried] + same_batch)
        action["formula"] = text
        if not name or "=" in name or "`" in name or len(name) > 60:
            raise StudyError("give the new column a short name")
        if name in self.X.columns or name == self.s.target or name in self.state["formulas"] or name in self.removed:
            raise StudyError(f"the name {name!r} is taken")
        table = self.X_ideas.drop(columns=self.state["drop"])
        try:
            formulas = {**self.state["formulas"], name: text}
            learn_formulas(formulas, table)
            from ..data.formulas import add_formulas

            v = add_formulas(learn_formulas(formulas, table), table)[name]
        except FormulaError as exc:
            raise StudyError(str(exc)) from None
        if v.nunique() < 2:
            raise StudyError("the new column has the same value in every row")
        return "change", {"formulas": {name: text}}

    def _spell_out(self, text: str, actions: list) -> str:
        """Models like to build on a column that they proposed a line earlier. Put its formula in
        the place of its name, so that every idea stands on its own."""
        import re

        made = {str(a.get("name")): str(a.get("formula")) for a in actions
                if isinstance(a, dict) and a.get("do") == "add_column"}
        for name in [n for n in made if n and n not in self.columns]:
            quoted = rf"`{re.escape(name)}`|(?<![\w`]){re.escape(name)}(?![\w`])"
            if len(text) < 1000 and name not in made[name]:
                text = re.sub(quoted, lambda _: f"({made[name]})", text)
        return text

    def _formula_columns(self, name: str) -> list[str]:
        from ..data.formulas import Formula

        return Formula(self.state["formulas"][name], self.columns).columns

    # ---- commands and records --------------------------------------------------------------------
    def command(self, action: Optional[dict] = None, state: Optional[dict] = None, tune: bool = False) -> str:
        """The ``mw train`` command of a state, with one action more."""
        st = dict(state or self.state)
        if action:
            if action.get("do") == "add_column":
                st["formulas"] = {**st["formulas"], action["name"]: action["formula"]}
            elif action.get("do") == "drop_columns":
                cols = action["columns"]
                st["drop"] = st["drop"] + ([cols] if isinstance(cols, str) else cols)
            elif action.get("do") == "try_algorithm":
                st["also"] = list(dict.fromkeys(st["also"] + [action["name"]]))
        argv = ["mw", "train", self.s.data, "--target", self.s.target, "--task", self.paradigm.value]
        if self.s.metric:
            argv += ["--metric", self.s.metric]
        drop = list(dict.fromkeys(self.removed + st["drop"]))
        if drop:
            argv += ["--drop", ",".join(drop)]
        for flag, col in (("--group-col", self.split["group_col"]), ("--time-col", self.split["time_col"])):
            if col:
                argv += [flag, col]
        for name, text in st["formulas"].items():
            argv += ["--formula", f"{name} = {text}"]
        if st["also"]:
            argv += ["--also", ",".join(st["also"])]
        if tune:
            argv += ["--tune", "50"]
        return " ".join(shlex.quote(a) for a in argv)

    def log(self, event: str, **data: Any) -> None:
        """One line of JSON per step, so that a UI can show the study live (AG-11)."""
        line = json.dumps({"time": round(time.time(), 1), "event": event, **data}, default=str)
        with open(self.folder / "log.jsonl", "a", encoding="utf-8") as fh:
            fh.write(line + "\n")

    def _save_state(self) -> None:
        import io

        from ..rag.storage import atomic_write_bytes, atomic_write_json

        buffer = io.BytesIO()
        np.save(buffer, self.base)
        atomic_write_bytes(self.folder / "base.npy", buffer.getvalue())
        atomic_write_json(self.folder / "study.json", {
            "settings": asdict(self.s), "decisions": self.decisions, "split": self.split, "state": self.state,
            "noise": self.noise, "tried": self.tried, "batches": self.batches, "dry": self.dry,
            "spent": round(self.seconds(), 1), "ended": self.ended, "rows": len(self.y), "check": self.check,
            "base": float(np.nanmean(self.base)), "fingerprint": self.fingerprint, "table": self.table,
            "tested_before": self.tested_before})

    def _read_state(self) -> dict:
        path = self.folder / "study.json"
        if not path.exists():
            raise StudyError(f"{self.folder} holds no study to continue")
        if (self.folder / "report.json").exists():
            raise StudyError(f"The study in {self.folder} is finished: see {self.folder / 'report.md'}")
        return json.loads(path.read_text(encoding="utf-8"))

    # ---- the end -----------------------------------------------------------------------------------
    def finish(self, llm: Optional[dict] = None, notes: Optional[list[dict]] = None) -> dict[str, Any]:
        """Train the study's model and plain ``mw train`` with the same time, open the locked test
        once, and save the better model trained on all rows (AG-7, AG-9)."""
        from ..ray_backend.auto import refit_on

        ideas_seconds = self.seconds()
        self.ended = True
        self._save_state()
        changed = bool(self.state["drop"] or self.state["formulas"] or self.state["also"])
        budget = max(0.0, 3600 * self.s.max_hours - ideas_seconds)
        # Tuning as long as the ideas took, or longer if that was one of the ideas
        tune = min(0.2 * budget, 1800.0 if self.state["tune"] else ideas_seconds)
        self.log("final", ideas_seconds=round(ideas_seconds, 1), changed=changed)
        plain_state = {"drop": [], "formulas": {}, "also": [], "tune": False}
        rival_tune = tune + ideas_seconds
        models: dict[str, Any] = {}
        times: dict[str, float] = {}
        if changed:
            self.say("Training the final model with the ideas that were kept ...")
            t0 = time.time()
            models["agent"] = self._train(self.state, tune)
            times["agent"] = ideas_seconds + time.time() - t0
        self.say("Training plain mw train with the same time, to compare ...")
        t0 = time.time()
        models["plain"] = self._train(plain_state, rival_tune)
        times["plain"] = time.time() - t0

        test = self._open_test(models)
        better = "agent" if changed and test["difference"] > 0 else "plain"
        self.say("Training the better one on all rows ...")
        state = self.state if better == "agent" else plain_state
        final = refit_on(models[better], self.X.drop(columns=state["drop"]), self.y)
        final.target = [self.s.target]
        final.save(self.folder / "model")
        tuned = {"agent": tune >= MIN_TUNE_SECONDS, "plain": rival_tune >= MIN_TUNE_SECONDS}
        self.report = {
            "kind": "agent", "goal": self.s.goal, "data": self.s.data, "target": self.s.target,
            "task": self.encoder.task_, "metric": self.metric, "rows": len(self.y),
            "tested_before": self.tested_before,
            "check": self.check["findings"], "decisions": self.decisions, "split": self.split,
            "left_out": self.removed, "notes": notes or [], "experiments": self.tried, "kept": self.state,
            "test": test, "verdict": self._verdict(test, changed), "delivered": better,
            "model_path": str((self.folder / "model").resolve()), "model": final.key,
            "commands": {k: self.command(state=self.state if k == "agent" else plain_state, tune=tuned[k])
                         for k in models},
            "llm": llm, "seconds": {k: round(v, 1) for k, v in times.items()}, "ideas_seconds": round(ideas_seconds, 1),
        }
        from ..rag.storage import atomic_write_json, atomic_write_text
        from .report import markdown

        atomic_write_json(self.folder / "report.json", self.report)
        atomic_write_text(self.folder / "report.md", markdown(self.report))
        self.log("finished", verdict=self.report["verdict"], delivered=better)
        return self.report

    def _train(self, state: dict, tune_seconds: float):
        from ..ray_backend.auto import auto_train

        fe = {"formulas": state["formulas"]} if state["formulas"] else True
        kw: dict[str, Any] = {}
        if self.times is not None:
            kw["times"] = pd.Series(self.times[self.work], name=self.split["time_col"])
        elif self.groups is not None:
            kw["groups"] = self.groups[self.work]
        if tune_seconds >= MIN_TUNE_SECONDS:
            kw.update(tune_samples=500, tune_seconds=tune_seconds)
        model, board = auto_train(self.paradigm, self.X_work.drop(columns=state["drop"]), self.y_work,
                                  metric=self.metric, feature_engineering=fe, id_columns=self.ids,
                                  column_types=self.s.column_types, device=self.s.device, neural=self.s.neural,
                                  also=state["also"] or None, random_state=self.s.seed, **kw)
        self.log("trained", drop=state["drop"], formulas=state["formulas"], model=model.key,
                 metrics=model.metrics, leaderboard=board.to_dict(orient="records"))
        return model

    def _open_test(self, models: dict[str, Any]) -> dict[str, Any]:
        """Scores on the locked rows with 95% intervals, by resampling whole groups or days."""
        from ..ray_backend.metrics import METRIC_MODES
        from ..ray_backend.validation import fold_predictions, scores_from_oof, take

        X, y = self.X.iloc[self._test], self.y.iloc[self._test]
        P = {k: fold_predictions(m.estimator, X, self.encoder) for k, m in models.items()}
        if self.times is not None:
            order = np.argsort(np.argsort(self.times[self._test], kind="stable"), kind="stable")
            units = order * TIME_BLOCKS // len(order)
        else:
            units = self.groups[self._test] if self.groups is not None else np.arange(len(y))
        members = _members(units)
        rng, sign = np.random.default_rng(self.s.seed), 1 if METRIC_MODES[self.metric] == "max" else -1

        def score(p, rows) -> float:
            return scores_from_oof(self.encoder, take(y, rows), p[rows], self.extra).get(self.metric, np.nan)

        everything = np.arange(len(y))
        out: dict[str, Any] = {"rows": len(y), "metric": self.metric,
                               "higher_is_better": sign > 0, **{k: score(p, everything) for k, p in P.items()}}
        draws: dict[str, list[float]] = {k: [] for k in P}
        for _ in range(BOOTSTRAPS if len(y) <= 20_000 else BOOTSTRAPS // 4):
            pick = np.concatenate([members[i] for i in rng.integers(0, len(members), len(members))])
            for k, p in P.items():
                draws[k].append(score(p, pick))
        for k, v in draws.items():
            out[f"{k}_interval"] = [float(q) for q in np.nanquantile(v, (.025, .975))]
        if "agent" in P:
            d = sign * (np.array(draws["agent"]) - np.array(draws["plain"]))
            out["difference"] = sign * (out["agent"] - out["plain"])  # above 0: the agent is better
            out["difference_interval"] = [float(q) for q in np.nanquantile(d, (.025, .975))]
        self.log("test", **out)
        return out

    def _verdict(self, test: dict, changed: bool) -> str:
        if not changed:
            return "No idea clearly helped, so you get plain mw train."
        low, high = test["difference_interval"]
        if low > 0:
            return "The ideas helped: better than plain mw train on the locked test."
        if high < 0:
            return "The ideas did harm on the locked test, so you get plain mw train."
        got = "the study's model" if test["difference"] > 0 else "plain mw train"
        return f"No clear difference from plain mw train on the locked test. You get {got}: it scored slightly better."


# ---- helpers ------------------------------------------------------------------------------------------
def _fingerprint(df: pd.DataFrame) -> str:
    h = pd.util.hash_pandas_object(df.astype(str), index=False)
    return format(int(h.to_numpy("uint64").sum(dtype="uint64")), "x")


def outcome(r: dict[str, Any]) -> dict[str, Any]:
    """One tried idea, for a program: an error change below 0 is better."""
    out = {"idea": r["label"], "verdict": r["verdict"]}
    if "gain_pct" in r:
        out.update(error_change_pct=-r["gain_pct"], standard_errors=-r["z"])
    if r.get("note"):
        out["note"] = r["note"]
    return out


def gain_z(base: np.ndarray, new: np.ndarray, units: np.ndarray, noise: float = 0.0) -> float:
    """Mean gain per row in standard errors. Rows of one unit (a person, a period) are not
    independent, so the error is counted over units. ``noise``: what a meaningless column does."""
    rows = ~np.isnan(base) & ~np.isnan(new)
    d = base[rows] - new[rows]
    if not len(d) or np.allclose(d, 0):
        return 0.0
    _, unit = np.unique(units[rows], return_inverse=True)
    n = unit.max() + 1
    if n < 2:
        return 0.0
    total = np.bincount(unit, weights=d - d.mean())
    se = float(np.hypot(np.sqrt((total ** 2).sum() * n / (n - 1)) / len(d), noise))
    return float(d.mean() / se) if se > 0 else 0.0


def _shuffled(groups: Optional[np.ndarray], seed: int) -> Optional[np.ndarray]:
    """Other numbers for the same groups: splits by group depend on nothing else."""
    if groups is None:
        return None
    _, codes = np.unique(groups, return_inverse=True)
    return np.random.default_rng(seed).permutation(codes.max() + 1)[codes]


def _members(units: np.ndarray) -> list[np.ndarray]:
    order = np.argsort(units, kind="stable")
    return np.split(order, np.flatnonzero(np.diff(units[order])) + 1)


def _merge(state: dict, change: dict) -> dict:
    return {**state, "drop": state["drop"] + [c for c in change.get("drop", []) if c not in state["drop"]],
            "formulas": {**state["formulas"], **change.get("formulas", {})}}


def _key(action: dict) -> str:
    do = action.get("do")
    if do == "add_column":
        return "add " + "".join(str(action.get("formula") or "").replace("`", "").split()).lower()
    if do == "drop_columns":
        cols = action.get("columns")
        return "drop " + "|".join(sorted(map(str, [cols] if isinstance(cols, str) else cols or [])))
    return f"{do} {action.get('name') or ''}".strip()


def _label(action: Any) -> str:
    if not isinstance(action, dict):
        return str(action)[:80]
    do = action.get("do")
    if do == "add_column":
        return f"{action.get('name')} = {action.get('formula')}"
    if do == "drop_columns":
        cols = action.get("columns")
        return "without " + (cols if isinstance(cols, str) else ", ".join(map(str, cols or [])))
    if do == "try_algorithm":
        return f"algorithm {action.get('name')}"
    return str(do)


def _remote():
    import ray

    @ray.remote(num_cpus=1, max_retries=1)
    def fold_loss(spec, build_opts, X, y, encoder, drop, formulas, tr, va, loss):
        import warnings

        from medley_waters.ray_backend.train import build_estimator
        from medley_waters.ray_backend.validation import fold_predictions, take

        warnings.simplefilter("ignore")
        X = X.drop(columns=drop)
        threads = {spec.threads_param: 1} if spec.threads_param else {}  # one CPU per task: more would only fight
        est = build_estimator(spec, threads, {**build_opts, "feature_engineering": {"formulas": formulas}})
        est.fit(take(X, tr), take(y, tr))
        P = fold_predictions(est, take(X, va), encoder)
        Y = np.asarray(encoder.transform(take(y, va)))
        if encoder.task_ == "regression":
            p, Y = P[:, 0], Y.astype("float64").ravel()
            if build_opts.get("target_transform") == "log":
                p, Y = np.log1p(np.maximum(p, 0)), np.log1p(Y)
            return np.abs(p - Y) if loss == "absolute" else (p - Y) ** 2
        P = np.clip(P, 1e-6, None)
        P = P / P.sum(axis=1, keepdims=True)
        return -np.log(P[np.arange(len(Y)), Y.astype(int)])

    return fold_loss


class _Lazy:
    """Ray is imported on first use, so that ``import medley_waters.agent`` stays light."""

    def remote(self, *args):
        if not hasattr(self, "fn"):
            self.fn = _remote()
        return self.fn.remote(*args)


_fold_loss = _Lazy()
