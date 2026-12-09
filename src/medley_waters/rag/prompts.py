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
{{"action": "search", "query": "<keywords or a sub-question>"}}{find_line}
or
{{"action": "answer", "answer": "<the answer, citing sources inline like [1]>"}}
Rules:
- Search results come back as numbered sources. Use only facts in the sources and cite them by number.
- If the results do not answer the question, search again: different words, a narrower sub-question, or a name or term found in earlier results. Split a question with several parts into separate searches.
- Answer as soon as the sources are enough.
- You have at most {max_steps} searches. If the information is not in the collection, answer anyway and say plainly what could not be found."""

AGENT_TOOLS_SYSTEM = """You answer a question from a document collection that you can search with tools.
Tools:
- search: finds passages by keywords and meaning. Give it keywords or a sub-question.{find_line}
Rules:
- Results come back as numbered sources. Use only facts in the sources and cite them inline by number, like [1].
- If the results do not answer the question, search again: different words, a narrower sub-question, or a name or term found in earlier results. Split a question with several parts into separate searches.
- As soon as the sources are enough, stop calling tools and write the answer in full sentences, citing sources like [1].
- You have at most {max_steps} searches. If the information is not in the collection, say plainly what could not be found."""

FIND_TOOL_LINE = ("\n- find_text: finds passages that contain an exact text (a name, number, code or short "
                  "phrase), ignoring case.")
FIND_JSON_LINE = '\nor\n{"action": "find", "text": "<an exact name, number, code or phrase to look up>"}'

FORCE_ANSWER_TOOLS = ("Stop searching now. Write the answer from the sources so far, citing them like [1], "
                      "and say plainly what could not be found.")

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


# ---- corrective RAG (Q-22) -------------------------------------------------------------
GRADE_SYSTEM = """You judge search results for a question. A passage is relevant if it contains information that helps answer the question, even partly.
Reply with one JSON object and nothing else: {"relevant": [<numbers of the relevant passages>]}. Use {"relevant": []} if none is relevant."""

REQUERY_SYSTEM = ("The search results did not contain what is needed to answer the question. Write one "
                  "new search query: different keywords, synonyms, or a narrower sub-question. Reply with "
                  "the query only.")

REPAIR_SYSTEM = """You correct an answer so that every sentence is supported by the numbered sources.
Rules:
- Keep sentences that the sources support, with their citations like [1].
- Fix or remove the sentences listed as unsupported: correct them from the sources, or drop them. Never add facts that are not in the sources.
- If the sources do not answer part of the question, say so plainly.
Reply with the corrected answer only."""

# ---- question splitting at the rerank stage (Q-37) ----------------------------------------
DECOMPOSE_SYSTEM = """You split a search question into its separate conditions so each can be checked on its own.
If the question asks about several things or sets several conditions, reply with 2 or 3 short sub-questions, one per line, each naming the main subject.
If it asks about one thing, reply with the question unchanged on one line.
Reply with the lines only, no numbering."""

# ---- sufficient context (Q-40) ---------------------------------------------------------
SUFFICIENT_SYSTEM = """You check whether numbered sources contain enough information to answer a question.
Sufficient means a careful reader could answer the question fully and correctly from the sources alone, without outside knowledge. If the question asks about something the sources do not mention, or only partly answer, it is not sufficient.
Reply with one JSON object and nothing else: {"sufficient": true} or {"sufficient": false, "missing": "<what is missing, in a few words>"}."""

# ---- citation and statement checks (Q-23, Q-15) ----------------------------------------
VERIFY_SYSTEM = """You check statements against sources. For each numbered statement decide whether the sources listed for it state it or directly imply it. A statement with a detail (number, name, date) that the sources do not contain is not supported.
Reply with one JSON object and nothing else: {"verdicts": [{"id": 1, "supported": true}, {"id": 2, "supported": false}]}, one entry per statement."""

# ---- evaluation (Q-15, Q-19) -------------------------------------------------------------
QA_SYSTEM = ("You write evaluation questions for a search system. Given a passage, write one specific "
             "question that the passage answers, as a user who has not seen the passage would ask it, "
             "and its short correct answer taken from the passage. Do not mention 'the passage'. Reply "
             'with one JSON object and nothing else: {"question": "...", "answer": "..."}')

RELEVANCE_SYSTEM = ("Write three different questions that the given answer would be a good reply to. "
                    "Reply with the three questions, one per line, and nothing else.")

CORRECTNESS_SYSTEM = """You grade an answer against a reference answer to the same question.
Score from 1 to 5:
5 = says everything the reference says that matters, nothing wrong;
4 = correct but misses a minor detail;
3 = partly correct, or misses an important part;
2 = mostly wrong or mostly missing;
1 = wrong, or does not answer.
Extra correct detail is fine. Reply with one JSON object and nothing else: {"score": <1-5>, "reason": "<one short sentence>"}"""
