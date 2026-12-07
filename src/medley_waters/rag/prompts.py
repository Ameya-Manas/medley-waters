"""Prompts for answering, the search agent, query rewriting and evaluation (SPEC Q-11)."""
from __future__ import annotations

INSUFFICIENT = "INSUFFICIENT:"

ANSWER_SYSTEM = """You answer questions using only the numbered sources given with the question.
Rules:
- Use only facts stated in the sources, not outside knowledge.
- Cite the sources you use inline, like [1] or [2][3], right after the sentence they support.
- Be concise and direct; lead with the answer.
- If the sources do not contain the information needed to answer, reply with one line that starts with "INSUFFICIENT:" followed by what is missing, and nothing else."""

AGENT_SYSTEM = """You answer a question from a document collection that you can search several times.
Reply on every turn with exactly one JSON object and nothing else, either
{{"action": "search", "query": "<keywords or a sub-question>"}}
or
{{"action": "answer", "answer": "<the answer, citing sources inline like [1]>"}}
Rules:
- Search results come back as numbered sources. Use only facts in the sources and cite them by number.
- If the results do not answer the question, search again: different words, a narrower sub-question, or a name or term found in earlier results. Split a question with several parts into separate searches.
- Answer as soon as the sources are enough.
- You have at most {max_steps} searches. If the information is not in the collection, answer anyway and say plainly what could not be found."""

FORCE_ANSWER = ("Stop searching now. Reply with the JSON answer object, using only the sources so far "
                "and saying plainly what could not be found.")

REWRITE_SYSTEM = ("Rewrite the user's last question so it can be understood without the conversation: "
                  "replace words like 'it', 'that' or 'they' with what they refer to. Keep the user's "
                  "wording otherwise and do not add new topics. Reply with the rewritten question only.")

ANSWER_REMINDER = ("Write the answer in full sentences. End each sentence with the number of the source "
                   "it comes from, for example: \"Orders ship in 2 days [3].\"")

QUESTION_SYSTEM = ("You write evaluation questions for a search system. Given a passage, write one "
                   "specific question that the passage answers, as a user who has not seen the passage "
                   "would ask it. Do not quote the passage at length or mention 'the passage'. Reply "
                   "with the question only.")

JUDGE_SYSTEM = """You check whether an answer is supported by its sources.
Split the answer into its factual claims and count how many are directly supported by the sources.
Reply with one JSON object and nothing else: {"claims": <number of claims>, "supported": <number supported>}.
An answer that only says the information is missing has 0 claims."""


def format_sources(hits, start: int = 1) -> str:
    parts = []
    for n, h in enumerate(hits, start=start):
        meta = h.meta
        where = [str(meta.get("title") or meta.get("source") or h.doc_id)]
        for key, label in (("page", "page"), ("row", "row"), ("rows", "rows"), ("item", "item")):
            if key in meta:
                where.append(f"{label} {meta[key]}")
        if meta.get("heading") and meta.get("heading") != meta.get("title"):
            where.append(f"section: {meta['heading']}")
        parts.append(f"[{n}] ({', '.join(where)})\n{h.text.strip()}")
    return "\n\n".join(parts)
