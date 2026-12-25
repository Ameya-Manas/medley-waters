"""The report of a study in plain words (SPEC AG-7)."""
from __future__ import annotations

from typing import Any


def number(x: float) -> str:
    return f"{x:,.0f}" if abs(x) >= 1000 else f"{x:.4g}" if abs(x) >= 1 else f"{x:.3f}"


def span(low_high: list[float]) -> str:
    return f"{number(low_high[0])} to {number(low_high[1])}"


def summary(r: dict[str, Any]) -> list[str]:
    """A few lines for the terminal."""
    t = r["test"]
    out = [r["verdict"], f"Locked test ({t['rows']:,} rows, {t['metric']}, "
                         f"{'higher' if t['higher_is_better'] else 'lower'} is better):"]
    if "agent" in t:
        out.append(f"  with the kept ideas  {number(t['agent']):>9}   (95%: {span(t['agent_interval'])})")
    out.append(f"  plain mw train       {number(t['plain']):>9}   (95%: {span(t['plain_interval'])})")
    if "difference" in t:
        out.append(f"  gain                 {number(t['difference']):>9}   (95%: {span(t['difference_interval'])})")
    if r.get("tested_before"):
        out.append(tested_before(r["tested_before"]))
    return out


def tested_before(n: int) -> str:
    return (f"This table was already tested in {n} earlier stud{'y' if n == 1 else 'ies'} in the same folder. If their "
            "reports led to this one, its locked test is no longer quite unseen, and the scores may be a little too good.")


def assumptions(r: dict[str, Any]) -> list[str]:
    out = []
    for d in r["decisions"]:
        if d["by"] != "assumed":
            continue
        undo = f" If you do know it in time: --keep {','.join(d['drop'])}" if d["action"].startswith("left out") else ""
        out.append(f"{d['finding']}. {d['question'] or ''} Nobody answered this, so: {d['action']}.{undo}")
    return out


def markdown(r: dict[str, Any]) -> str:
    t = r["test"]
    out = [f"# Study: {r['target']}", "", f"**{r['verdict']}**", ""]
    if r["goal"]:
        out += [f"Goal: {r['goal']}", ""]
    out += [f"{r['rows']:,} rows, {r['task']}, measured by {t['metric']} "
            f"({'higher' if t['higher_is_better'] else 'lower'} is better).", ""]
    if r.get("tested_before"):
        out += [tested_before(r["tested_before"]), ""]
    if assumptions(r):
        out += ["## What was assumed", "", *[f"- {a}" for a in assumptions(r)], ""]
    if r["notes"]:
        out += ["## Columns worth a second look", "",
                "The language model suspects that these are not known yet when you predict. They were kept.", "",
                *[f"- `{n['column']}`: {n['why']}" for n in r["notes"]], ""]
    out += ["## The data check", ""]
    out += [f"- {f['message']}" for f in r["check"]] or ["Nothing was found."]
    if r["decisions"]:
        out += ["", "| Finding | Decision | By |", "|---|---|---|",
                *[f"| {_cell(d['finding'])} | {_cell(d['action'])} | {d['by']} |" for d in r["decisions"]]]
    out += ["", "## The locked test", "",
            f"{t['rows']:,} rows were set aside before any idea was tried, and used once.", "",
            "| | Score | 95% interval | Time |", "|---|---|---|---|"]
    if "agent" in t:
        out.append(f"| With the kept ideas | {number(t['agent'])} | {span(t['agent_interval'])} | "
                   f"{r['seconds']['agent']:.0f} s |")
    out.append(f"| Plain `mw train` | {number(t['plain'])} | {span(t['plain_interval'])} | "
               f"{r['seconds']['plain']:.0f} s |")
    if "difference" in t:
        out += ["", f"Gain: {number(t['difference'])} (95% interval {span(t['difference_interval'])})."]
    out += ["", f"The saved model (`{r['model_path']}`, {r['model']}) was then trained on all rows with the same "
                "settings.", "", "## Every experiment", ""]
    if r["experiments"]:
        out += ["Change in the error of a quick tree model on the working rows; below 0% is better. An idea is kept "
                "only if its gain is clearly larger than luck, on two sets of folds.", "",
                "| Batch | Idea | Error | Result |", "|---|---|---|---|"]
        for e in r["experiments"]:
            gain = f"{-e['gain_pct']:+.2f}%" if "gain_pct" in e else ""
            note = f" ({e['note']})" if e.get("note") else ""
            out.append(f"| {e['batch']} | `` {_cell(e['label'])} `` | {gain} | {_cell(e['verdict'] + note)} |")
    else:
        out.append("No ideas were tried.")
    out += ["", "## Repeat it", "", "```bash", *r["commands"].values(), "```", ""]
    if r["llm"]:
        u = r["llm"]
        out += [f"Ideas came from {u['model']} ({u['calls']} calls, {u['input_tokens'] + u['output_tokens']:,} tokens"
                + (", online" if u["online"] else ", on this machine") + ").", ""]
    elif any(e["source"] == "assistant" for e in r["experiments"]):
        out += ["Ideas came from an assistant, through `mw mcp`.", ""]
    return "\n".join(out)


def _cell(text: Any) -> str:
    return str(text).replace("|", "\\|").replace("\n", " ")
