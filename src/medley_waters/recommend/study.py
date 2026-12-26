"""A study for recommenders: an honest score, and settings beyond the plain command (SPEC U-33).

    from medley_waters.recommend import run_study

    report = run_study("purchases.csv", folder="mw-models/shop-study")
    report["verdict"]            # in words
    report["test"]["plain"]      # what plain mw recommend is really worth on later events

The events are cut in three by time:

1. the oldest are for learning;
2. the middle ones are for comparing methods and settings, and for mixing the best;
3. the latest fifth is locked away. It is scored once, at the end: the recommender with the
   settings that were kept against plain ``mw recommend train``, on the same users.

The better one is then trained on all events. No language model is needed; whoever has ideas
(a person, or an assistant through ``mw mcp``) can add settings to try.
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

from .models import ALGORITHMS, MODELS, make_model, sample_params

LOCKED = 0.2             # share of the events, the latest ones
KEEP_Z = 2.0             # gain in standard errors over users, on the last comparison period
RECENT = 0.25            # learn only from the latest quarter of the events
HALF_LIVES = (0.003, 0.01, 0.03, 0.3)
SETTINGS = 6             # random settings of each of the best algorithms
COMPARE_USERS = 10_000    # as many as mw recommend train uses
MIN_USERS = 100          # with something to find in the locked part
BOOTSTRAPS = 1000
METRICS = ("ndcg", "recall", "precision", "hit_rate")


class StudyError(ValueError):
    pass


@dataclass
class StudySettings:
    data: str = "DATA"                      # shown in the commands of the report
    items: Optional[str] = None
    users: Optional[str] = None
    user_col: Optional[str] = None
    item_col: Optional[str] = None
    rating_col: Optional[str] = None
    time_col: Optional[str] = None
    item_id_col: Optional[str] = None
    user_id_col: Optional[str] = None
    positive_threshold: Optional[float] = None
    repeats: str = "auto"
    k: int = 10
    metric: str = "ndcg@10"
    neural: Optional[str] = None
    device: Optional[str] = None
    max_hours: float = 1.0                  # for trying settings; the final models come on top
    seed: int = 0
    ideas: list[dict[str, Any]] = field(default_factory=list)  # {"algorithm": ..., "params": {...}} to try as well


def run_study(interactions: Any, *, folder: Path | str, items: Any = None, users: Any = None,
              settings: Optional[StudySettings] = None, say: Callable[[str], None] = lambda text: None,
              **options: Any) -> dict[str, Any]:
    """Cut, compare, open the locked part once, and save the better recommender in ``folder``/model.
    ``options`` are the fields of ``StudySettings``. Returns the report (also report.json and report.md)."""
    s = settings or StudySettings(**options)
    if isinstance(interactions, (str, Path)) and s.data == "DATA":
        s.data = str(interactions)
    return _Study(interactions, items if items is not None else s.items, users if users is not None else s.users,
                  s, Path(folder), say).run()


class _Study:
    def __init__(self, interactions, items, users, s: StudySettings, folder: Path, say) -> None:
        from .data import read_table
        from .evaluate import parse_metric

        self.s, self.folder, self.say, self.started = s, folder, say, time.time()
        self.measure, k = parse_metric(s.metric, s.k)
        if self.measure not in METRICS:
            raise StudyError(f"A study compares users one by one, so the metric must be one of {', '.join(METRICS)}")
        s.metric = f"{self.measure}@{k}"
        self.k = k
        for idea in s.ideas:
            _check_idea(idea)
        if folder.exists() and any(folder.iterdir()):
            raise StudyError(f"{folder} is not empty. Choose another folder")
        self.location = interactions
        self.items = read_table(items) if items is not None else None
        self.users = read_table(users) if users is not None else None
        self._cut(read_table(interactions))
        folder.mkdir(parents=True, exist_ok=True)

    # ---- three parts by time ---------------------------------------------------------------------
    def _cut(self, raw: pd.DataFrame) -> None:
        from .data import _ids, _to_seconds, detect_columns, load_interactions, repeats_mode

        s = self.s
        cols = detect_columns(raw, s.user_col, s.item_col, None if s.rating_col in ("none", "") else s.rating_col,
                              s.time_col)
        if cols.time is None:
            raise StudyError("A study needs to know when each event was: the latest events are its test. Name the "
                             "time column with --time-col, or use mw recommend train")
        if s.rating_col in ("none", ""):
            cols.value = None
        df = raw.copy(deep=False)
        for c in (cols.user, cols.item):        # ids as they are written in the file (U-4)
            df[c] = _ids(self.location, raw, c).to_numpy(dtype=object)
        t = _to_seconds(df[cols.time])
        df, t = df[~np.isnan(t)], t[~np.isnan(t)]
        cut = float(np.quantile(t, 1 - LOCKED)) if len(t) else 0.0
        locked = t >= cut
        if not locked.any() or locked.all():
            raise StudyError(f"The events cannot be cut by time: {cols.time} has the same value nearly everywhere")
        self.all, self.work, self.locked, self.cols = df, df[~locked], df[locked], cols
        self.columns = {"user_col": cols.user, "item_col": cols.item, "rating_col": cols.value or "none",
                        "time_col": cols.time}
        # What counts as liked, and whether repeats count, is settled without the locked part
        self.inter = load_interactions(self.work, positive_threshold=s.positive_threshold, **{
            {"rating_col": "value_col"}.get(k, k): v for k, v in self.columns.items()})
        self.threshold = self.inter.feedback.get("positive_threshold")
        self.repeats, self.why_repeats = repeats_mode(s.repeats, self.inter)
        both = set(self.work[cols.user].astype(str)) & set(self.locked[cols.user].astype(str))
        if len(both) < MIN_USERS:
            raise StudyError(f"Only {len(both)} users have events both before and after {_day(cut)}, the start of the "
                             f"locked part; a study needs at least {MIN_USERS}. Use mw recommend train")
        self.cut = cut
        self.table = _fingerprint(df[[c for c in (cols.user, cols.item, cols.value, cols.time) if c]])
        self.span = [float(t.min()), float(t.max())]

    def _options(self) -> dict[str, Any]:
        s = self.s
        return dict(items=self.items, users=self.users, item_id_col=s.item_id_col, user_id_col=s.user_id_col,
                    positive_threshold=self.threshold, feedback=self.inter.feedback["feedback"],
                    repeats="on" if self.repeats else "off", k=self.k, metric=s.metric, neural=s.neural,
                    device=s.device, seed=s.seed, data_name=s.data, **self.columns)

    # ---- the steps -------------------------------------------------------------------------------------
    def run(self) -> dict[str, Any]:
        from .recommender import train_recommender

        s = self.s
        self.tested_before = self._earlier_tests()
        self.log("started", settings=asdict(s), rows=len(self.all), cut=self.cut)
        self._write_state()
        self.say(f"{len(self.locked):,} events from {_day(self.cut)} on are locked away until the end. "
                 f"{len(self.work):,} earlier ones are for learning and comparing.")
        seconds = {}
        t0 = time.time()
        self.say("Plain mw recommend train on the earlier events ...")
        plain = train_recommender(self.work, **self._options())
        seconds["plain"] = time.time() - t0
        self.log("plain", algorithm=plain.report["algorithm"], params=plain.report["params"],
                 score=plain.report["metrics"].get(s.metric), seconds=round(seconds["plain"], 1))
        self.say(f"  chose {plain.report['algorithm']}, {s.metric} {plain.report['metrics'].get(s.metric, 0):.4f} "
                 f"on the middle part")

        t0 = time.time()
        tried = self._try(plain.report)
        kept = [{"algorithm": e["algorithm"], "params": e["params"]} for e in tried if e["verdict"] == "kept"]
        recipe = self._mix(kept) if self.measured else []
        seconds["ideas"] = time.time() - t0
        usual = _recipe(plain.report)
        models, recipes = {"plain": plain}, {"plain": usual}
        changed = bool(recipe) and (len(recipe) > 1 or usual["stage2"] is not None or
                                    _key(*recipe[0][:2]) != _key(*usual["configs"][0][:2]))
        if changed:
            t0 = time.time()
            self.say("The result: " + " + ".join(
                (f"{c[2]:.0%} " if len(c) == 3 else "") + label({"algorithm": c[0], "params": c[1]}) for c in recipe))
            recipes["study"] = {"configs": recipe, "stage2": None}
            models["study"] = self._train(self.work, recipes["study"])
            seconds["study"] = time.time() - t0

        self.say("Opening the locked part, once ...")
        test = self._open(models)
        best = "study" if test.get("difference", 0) > 0 else "plain"
        r = models[best].report
        self.say("Training the better one on all events ...")
        t0 = time.time()
        final = self._train(self.all, recipes[best])
        seconds["final"] = time.time() - t0
        report = {
            "kind": "recommend-study", "data": s.data, "metric": s.metric, "rows": len(self.all),
            "columns": self.columns, "liked_from": self.threshold,
            "repeats": {"on": self.repeats, "reason": self.why_repeats},
            "locked": {"from": _day(self.cut), "until": _day(self.span[1]), "events": len(self.locked),
                       "earlier_events": len(self.work), "earlier_from": _day(self.span[0])},
            "tested_before": self.tested_before, "experiments": tried, "kept": kept, "test": test,
            "plain_reported": plain.report["metrics"].get(s.metric), "verdict": _verdict(test, changed),
            "delivered": best, "algorithm": r["algorithm"], "recipe": recipes[best],
            "model_path": str((self.folder / "model").resolve()),
            "commands": {"plain": self.command(), "delivered": self.command(recipes[best])},
            "seconds": {k: round(v, 1) for k, v in {**seconds, "total": time.time() - self.started}.items()},
        }
        final.report["study"] = {k: report[k] for k in ("verdict", "delivered", "test", "locked", "tested_before")}
        final.save(self.folder / "model")

        from ..rag.storage import atomic_write_json, atomic_write_text

        atomic_write_json(self.folder / "report.json", json.loads(json.dumps(report, default=str)))
        atomic_write_text(self.folder / "report.md", markdown(report))
        self.log("finished", verdict=report["verdict"], delivered=best)
        return report

    def _train(self, events: pd.DataFrame, recipe: dict[str, Any]):
        from .recommender import train_recommender

        return train_recommender(events, configs=recipe["configs"], stage2=recipe["stage2"] or "off", **self._options())

    # ---- trying settings -------------------------------------------------------------------------------
    def plan(self, report: dict[str, Any]) -> list[tuple[str, dict[str, Any]]]:
        """What is tried: the ideas that came with the study; how fast "popular lately" forgets; for every
        algorithm but the neural ones, other settings and learning from recent events only."""
        usual = [r for r in report["leaderboard"] if r["algorithm"] in MODELS and "error" not in r]
        best = [r["algorithm"] for r in usual if ALGORITHMS[r["algorithm"]]["family"] != "baseline"
                and not ALGORITHMS[r["algorithm"]].get("neural")]
        out: list[tuple[str, dict[str, Any]]] = [(i["algorithm"], dict(i.get("params") or {})) for i in self.s.ideas]
        out += [("recent_popularity", {"half_life": h}) for h in HALF_LIVES]
        out += [(a, {"recent": RECENT}) for a in best]
        settings = [sample_params(a, SETTINGS, self.s.seed)[1:] for a in best]
        for row in range(SETTINGS):
            out += [(a, p[row]) for a, p in zip(best, settings) if row < len(p)]
        known = {_key(r["algorithm"], r["params"]) for r in usual}
        out = [c for i, c in enumerate(out) if _key(*c) not in known and _key(*c) not in {_key(*d) for d in out[:i]}]
        # The user's ideas first, then the quick algorithms: when the time is up, the slow ones are left out
        cost = {r["algorithm"]: r.get("fit_seconds") or 0.0 for r in usual}
        mine = len({_key(i["algorithm"], i.get("params")) for i in self.s.ideas} - known)
        return out[:mine] + sorted(out[mine:], key=lambda c: cost.get(c[0], 0.0))

    def _try(self, report: dict[str, Any]) -> list[dict[str, Any]]:
        """Measure every setting on the last comparison period, and those that look better also on
        the period before. A setting replaces the usual one of its algorithm only when it is clearly
        better on the one and also better on the other."""
        import ray

        from .periods import take_period
        from .recommender import _context

        middle = take_period(self.inter, repeats=self.repeats, split="time", test_size=0.2, seed=self.s.seed)
        before = take_period(middle.learn, repeats=self.repeats, split="time", test_size=0.2, seed=self.s.seed)
        ctx = {}
        for name, p in (("middle", middle), ("before", before)):
            c = _context(p, None, 1.0, self.k, self.repeats, COMPARE_USERS, np.random.default_rng(self.s.seed))
            if c is None or len(c.users) < 2:
                self.log("ideas", note="too few users to compare settings")
                self.measured = {}
                return []
            ctx[name] = c
        plan = self.plan(report)
        self.say(f"Trying {len(plan)} settings on the middle part ({len(ctx['middle'].users):,} users) ...")
        put = {n: (ray.put(p.X), {q: ray.put(T) for q, T in p.times.items()}, ray.put(ctx[n]))
               for n, p in (("middle", middle), ("before", before))}
        started, budget = time.time(), 3600 * self.s.max_hours

        def measure(period: str, configs: list) -> list[Any]:  # time is kept for the second look
            return self._measure(put[period], ctx[period], configs, started + budget * (0.6 if period == "middle" else 1))

        board = [r for r in report["leaderboard"] if r["algorithm"] in MODELS and "error" not in r]
        base = {r["algorithm"]: r["params"] for i, r in enumerate(board)     # neural models only if they do well
                if r["algorithm"] != "popularity" and (i < 3 or not ALGORITHMS[r["algorithm"]].get("neural"))}
        base.update({a: {} for a, _ in plan if a not in base})
        algorithms = list(base)
        first = measure("middle", [(a, base[a]) for a in algorithms] + plan)
        self.middle, self.ctx = middle, ctx["middle"]
        self.measured = {_key(a, p): (a, p, got) for (a, p), got in zip([(a, base[a]) for a in algorithms] + plan, first)}
        self.usual = [_key(a, base[a]) for a in algorithms]
        first = [self._values(got, ctx["middle"]) for got in first]
        ref = dict(zip(algorithms, first))
        tried = []
        for (a, p), new in zip(plan, first[len(algorithms):]):
            e: dict[str, Any] = {"algorithm": a, "params": p}
            if isinstance(new, str) or isinstance(ref[a], str):
                e["verdict"] = new if isinstance(new, str) else ref[a]
            else:
                e.update(_compare(new, ref[a]))
                e["verdict"] = "looks better" if e["z"] > KEEP_Z else "no clear gain"
            tried.append(e)
        look = [e for e in tried if e["verdict"] == "looks better"]
        if look:
            again = list(dict.fromkeys(e["algorithm"] for e in look))
            second = [self._values(got, ctx["before"]) for got in measure(
                "before", [(a, base[a]) for a in again] + [(e["algorithm"], e["params"]) for e in look])]
            ref2 = dict(zip(again, second))
            for e, new in zip(look, second[len(again):]):
                if isinstance(new, str) or isinstance(ref2[e["algorithm"]], str):
                    e["verdict"] = "not confirmed: " + (new if isinstance(new, str) else ref2[e["algorithm"]])
                    continue
                e["before"] = _compare(new, ref2[e["algorithm"]])
                e["verdict"] = "confirmed" if e["before"]["gain_pct"] > 0 else "not confirmed on the period before"
        for a in algorithms:
            sure = [e for e in tried if e["algorithm"] == a and e["verdict"] == "confirmed"]
            sure.sort(key=lambda e: -(e["gain_pct"] + e["before"]["gain_pct"]))
            for i, e in enumerate(sure):
                e["verdict"] = "kept" if i == 0 else "better, but another setting gained more"
        for e in tried:
            self.log("tried", **e)
            if "gain_pct" in e:
                self.say(f"  {label(e):<60} {e['gain_pct']:+6.1f}%  {e['verdict']}")
        return tried

    def _measure(self, put, ctx, configs: list, deadline: float) -> list[Any]:
        """For each setting the best items for each user, or in words why there are none."""
        import os

        import ray

        from .recommender import _fit_eval_task, _resources
        from .stage2 import POOL

        X, times, ctx_ref = put
        n_items = len(ctx.allowed)
        cpus = int(ray.cluster_resources().get("CPU", os.cpu_count() or 1))
        task = ray.remote(_fit_eval_task)
        refs = []
        for a, p in configs:
            need = _resources(a, cpus, 1, n_items)
            refs.append(task.options(**need).remote(a, p, X, times[MODELS[a].times_kind], ctx_ref, self.s.device,
                                                    self.s.seed, int(need["num_cpus"]), None, max(POOL, self.k)))
        done, left = ray.wait(refs, num_returns=len(refs), timeout=max(1.0, deadline - time.time()))
        for r in left:
            ray.cancel(r, force=True)
        finished, out = set(done), []
        for r in refs:
            if r not in finished:
                out.append("not measured: the time was up")
                continue
            got = ray.get(r)
            out.append(f"failed: {got['error']}" if "error" in got else got["cands"])
        return out

    def _values(self, got: Any, ctx) -> Any:
        """One value per user from the best items; words stay words."""
        from .evaluate import per_user_metrics

        return got if isinstance(got, str) else per_user_metrics(got.idx, ctx.truth[ctx.users], self.k)[self.measure]

    def _mix(self, kept: list[dict[str, Any]]) -> list[tuple]:
        """The usual and the kept settings, mixed so that they do best on the middle part:
        (algorithm, params, weight), or one (algorithm, params) that no other one improves."""
        from .stage2 import Features, Shortlist, mix

        keys = list(dict.fromkeys(self.usual + [_key(e["algorithm"], e["params"]) for e in kept]))
        parts = [self.measured[k] for k in keys if not isinstance(self.measured[k][2], str)]
        if not parts:
            return []
        self.say(f"Mixing the {len(parts)} usual and kept settings ...")
        p, c = self.middle, self.ctx
        here = Shortlist.of([got for _, _, got in parts], p.truth[c.users], c.users, np.diff(p.X.indptr)[c.users],
                            Features(p.X, p.times["last"], None, None))
        w = mix(here, self.measure, self.k)
        chosen = [(a, params, round(float(x / w.sum()), 4)) for (a, params, _), x in zip(parts, w) if x > 0]
        self.log("mixed", recipe=chosen)
        return chosen if len(chosen) > 1 else [chosen[0][:2]]

    # ---- the locked part ---------------------------------------------------------------------------------
    def _open(self, models: dict[str, Any]) -> dict[str, Any]:
        """Score each recommender once on the locked events, for the same users, with 95% intervals
        by drawing users again and again."""
        from .later import score_later

        scores = {}
        for name, rec in models.items():
            scores[name] = score_later(rec, self.locked, k=self.k, seed=self.s.seed)
        first = next(iter(scores.values()))
        if len(first.per_user) < 2:
            raise StudyError("Nobody with a history found something new to like in the locked part")
        each = {n: r.per_user[self.measure].to_numpy() for n, r in scores.items()}
        each["popular"] = self._popular(models["plain"], first)
        rng = np.random.default_rng(self.s.seed)
        n = len(first.per_user)
        draws = rng.integers(0, n, (BOOTSTRAPS, n))
        out: dict[str, Any] = {"users": n, "metric": self.s.metric, "new_users": first.detail["new_users"],
                               **{name: float(v.mean()) for name, v in each.items()},
                               "metrics": {name: r.metrics for name, r in scores.items()}}
        boot = {name: v[draws].mean(1) for name, v in each.items()}
        for name, b in boot.items():
            out[f"{name}_interval"] = [float(q) for q in np.quantile(b, (.025, .975))]
        if "study" in each:
            out["difference"] = out["study"] - out["plain"]
            out["difference_interval"] = [float(q) for q in np.quantile(boot["study"] - boot["plain"], (.025, .975))]
        self.log("test", **out)
        return out

    def _popular(self, rec, scored) -> np.ndarray:
        """The same users when everybody just gets what is popular."""
        import copy

        from .later import score_later

        simple = copy.copy(rec)
        simple.model = make_model("popularity").fit(rec.X)
        return score_later(simple, self.locked, k=self.k, users=list(scored.per_user.index)).per_user[
            self.measure].to_numpy()

    # ---- commands and records ------------------------------------------------------------------------------
    def command(self, recipe: Optional[dict[str, Any]] = None) -> str:
        s = self.s
        argv = ["mw", "recommend", "train", s.data]
        for flag, v in (("--items", s.items), ("--users", s.users), ("--user-col", self.columns["user_col"]),
                        ("--item-col", self.columns["item_col"]), ("--rating-col", self.columns["rating_col"]),
                        ("--time-col", self.columns["time_col"]), ("--item-id-col", s.item_id_col),
                        ("--user-id-col", s.user_id_col), ("--neural", s.neural)):
            if v:
                argv += [flag, str(v)]
        if self.threshold is not None:
            argv += ["--positive-threshold", f"{self.threshold:g}"]
        argv += ["--repeats", "on" if self.repeats else "off"]
        if s.metric != "ndcg@10":
            argv += ["-k", str(self.k), "--metric", s.metric]
        if s.seed:
            argv += ["--seed", str(s.seed)]
        if recipe:
            argv += ["--configs", json.dumps(recipe["configs"]), "--stage2", recipe["stage2"] or "off"]
        return " ".join(shlex.quote(a) for a in argv)

    def log(self, event: str, **data: Any) -> None:
        """One line of JSON per step, so that a UI can show the study live (AG-11)."""
        self.folder.mkdir(parents=True, exist_ok=True)
        with open(self.folder / "log.jsonl", "a", encoding="utf-8") as fh:
            fh.write(json.dumps({"time": round(time.time(), 1), "event": event, **data}, default=str) + "\n")

    def _write_state(self) -> None:
        from ..rag.storage import atomic_write_json

        atomic_write_json(self.folder / "recommend-study.json", {
            "settings": asdict(self.s), "table": self.table, "cut": self.cut, "tested_before": self.tested_before})

    def _earlier_tests(self) -> int:
        """Finished studies of the same events next to this one (as AG-14)."""
        from ..rag.storage import read_json

        n = 0
        for path in self.folder.resolve().parent.glob("*/recommend-study.json"):
            try:
                n += (path.parent / "report.json").exists() and read_json(path).get("table") == self.table
            except (OSError, ValueError, AttributeError):
                continue
        return n


def why_not(interactions: Any, *, user_col: str, item_col: str, time_col: Optional[str]) -> Optional[str]:
    """In words why these events cannot have a study; None if they can. Opens nothing but the times."""
    from .data import _to_seconds, read_table

    if not time_col:
        return "there is no time column"
    df = read_table(interactions)
    try:
        t = _to_seconds(df[time_col])
    except ValueError as exc:
        return str(exc)
    if np.isnan(t).all():
        return f"{time_col} holds no times"
    locked = t >= np.quantile(t[~np.isnan(t)], 1 - LOCKED)
    both = len(set(df[user_col][locked].astype(str)) & set(df[user_col][t < t[locked].min()].astype(str)))
    return f"only {both} users have events in both the early and the latest part" if both < MIN_USERS else None


# ---- helpers ------------------------------------------------------------------------------------------------
def _check_idea(idea: Any) -> None:
    if not isinstance(idea, dict) or idea.get("algorithm") not in MODELS:
        raise StudyError(f"An idea is {{\"algorithm\": ..., \"params\": {{...}}}} with one of {', '.join(MODELS)}; "
                         f"got {idea!r}")
    params = idea.get("params") or {}
    if not isinstance(params, dict):
        raise StudyError(f"params must be names with values, got {params!r}")
    try:
        make_model(idea["algorithm"], params)
    except (TypeError, ValueError) as exc:
        raise StudyError(f"{idea['algorithm']}: {exc}") from exc


def _key(algorithm: str, params: Optional[dict[str, Any]]) -> str:
    """The same settings give the same key, whether a usual value is written out or not."""
    return json.dumps([algorithm, make_model(algorithm, dict(params or {})).params], sort_keys=True, default=str)


def _recipe(report: dict[str, Any]) -> dict[str, Any]:
    """What a trained recommender is made of, to train the same again on more events."""
    st = report.get("stage2") or {}
    if st.get("chosen") not in ("blend", "ranker"):
        return {"configs": [(report["algorithm"], report["params"])], "stage2": None}
    parts = [(c["algorithm"], c["params"]) for c in st["components"]]
    if st["chosen"] == "ranker":                           # it learns again from the latest events
        return {"configs": parts, "stage2": "ranker"}
    mixed = [(a, p, w) for (a, p), w in zip(parts, st["estimates"]["blend"]["weights"]) if w > 0]
    return {"configs": mixed if len(mixed) > 1 else [mixed[0][:2]], "stage2": None}


def label(e: dict[str, Any]) -> str:
    return e["algorithm"] + "".join(f" {k}={v}" for k, v in e["params"].items())


def _compare(new: np.ndarray, old: np.ndarray) -> dict[str, float]:
    d = new - old
    se = float(d.std(ddof=1)) / len(d) ** 0.5
    return {"score": round(float(new.mean()), 5), "usual": round(float(old.mean()), 5),
            "gain_pct": round(100 * float(d.mean()) / max(float(old.mean()), 1e-9), 2),
            "z": round(float(d.mean()) / se, 2) if se > 0 else 0.0}


def _day(seconds: float) -> str:
    """The date of a time in seconds; other numbers (steps, days) as they are."""
    if 1e8 < seconds < 1e10:
        return pd.Timestamp(seconds, unit="s").strftime("%Y-%m-%d")
    return pd.Timestamp(seconds, unit="ms").strftime("%Y-%m-%d") if 1e11 < seconds < 1e13 else f"{seconds:g}"


def _fingerprint(df: pd.DataFrame) -> str:
    h = pd.util.hash_pandas_object(df.astype(str), index=False)
    return format(int(h.to_numpy("uint64").sum(dtype="uint64")), "x")


def _verdict(test: dict[str, Any], changed: bool) -> str:
    if not changed:
        return "Nothing beat the usual choice, so you get plain mw recommend, now with a score that you can trust."
    low, high = test["difference_interval"]
    if low > 0:
        return "The study helped: its recommender is better than plain mw recommend on the locked events."
    if high < 0:
        return "The study's recommender is worse on the locked events, so you get plain mw recommend."
    got = "the study's recommender" if test["difference"] > 0 else "plain mw recommend"
    return f"No clear difference from plain mw recommend on the locked events. You get {got}: it scored slightly better."


NAMES = {"study": "The study's recommender", "plain": "Plain `mw recommend`", "popular": "Just what is popular"}


def summary(r: dict[str, Any]) -> list[str]:
    """A few lines for the terminal."""
    t = r["test"]
    out = [r["verdict"], f"Locked events, from {r['locked']['from']} on ({t['users']:,} users, {t['metric']}, higher is "
                         "better):"]
    for name, text in NAMES.items():
        if name in t:
            low, high = t[f"{name}_interval"]
            out.append(f"  {text.replace('`', ''):<24} {t[name]:.4f}   (95%: {low:.4f} to {high:.4f})")
    if "difference" in t:
        low, high = t["difference_interval"]
        out.append(f"  {'gain':<24} {t['difference']:+.4f}   (95%: {low:+.4f} to {high:+.4f})")
    if r["tested_before"]:
        out.append(_tested_before(r["tested_before"]))
    return out


def _tested_before(n: int) -> str:
    return (f"These events were already tested in {n} earlier stud{'y' if n == 1 else 'ies'} in the same folder. If their "
            "reports led to this one, the scores may be a little too good.")


def markdown(r: dict[str, Any]) -> str:
    t, lock = r["test"], r["locked"]
    out = [f"# Study: recommendations from {Path(str(r['data'])).name}", "", f"**{r['verdict']}**", "",
           "## Three parts by time", "",
           f"- {lock['earlier_events']:,} events from {lock['earlier_from']} until {lock['from']}: the oldest for "
           "learning, the later ones for comparing methods and settings.",
           f"- {lock['events']:,} events from {lock['from']} until {lock['until']}: locked away, and scored once.", "",
           "## The locked events", "",
           f"{t['users']:,} users who had a history and liked something new. {t['metric']}, higher is better.", "",
           "| | Score | 95% interval |", "|---|---|---|"]
    for name, text in NAMES.items():
        if name in t:
            low, high = t[f"{name}_interval"]
            out.append(f"| {text} | {t[name]:.4f} | {low:.4f} to {high:.4f} |")
    if "difference" in t:
        low, high = t["difference_interval"]
        out += ["", f"Gain: {t['difference']:+.4f} (95% interval {low:+.4f} to {high:+.4f})."]
    if t["new_users"]:
        out += ["", f"{t['new_users']:,} more users were new in the locked part. They get what is popular, and are not in "
                    "these scores."]
    if r["tested_before"]:
        out += ["", _tested_before(r["tested_before"])]
    out += ["", f"The saved recommender (`{r['model_path']}`, {r['algorithm']}) was then trained on all events.", "",
            "## Every setting that was tried", "",
            "Compared with the usual setting of the same algorithm on the middle part. A setting is kept only if its "
            "gain there is clearly larger than luck, and if it also gains on the period before. The study's recommender "
            "is the best mix of the usual and the kept settings on the middle part.", "",
            "| Setting | Gain | On the period before | Result |", "|---|---|---|---|"]
    for e in r["experiments"]:
        gain = f"{e['gain_pct']:+.1f}%" if "gain_pct" in e else ""
        before = f"{e['before']['gain_pct']:+.1f}%" if e.get("before") else ""
        out.append(f"| {label(e)} | {gain} | {before} | {e['verdict']} |")
    out += ["", "## Repeat it", "", "```bash", r["commands"]["plain"], r["commands"]["delivered"], "```", ""]
    return "\n".join(out)
