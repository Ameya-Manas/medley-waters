"""Answer cache and conversation memory (SPEC Q-12, Q-13), in ``cache.sqlite``.

- Exact-answer cache (on by default): the same question, on the same documents, with the
  same retrieval and LLM settings, returns the stored answer instantly. Every entry is
  tied to the index fingerprint, so changing a document invalidates it.
- Semantic cache (opt-in): reuse the answer of a near-identical question (cosine of the
  question embeddings >= ``semantic_threshold``).
- Short-term memory (on by default): the last ``memory_turns`` questions and answers of
  a session. A follow-up question is rewritten into a standalone one before searching,
  and the turns are shown to the LLM.
- Long-term memory (opt-in): every turn of every session is kept with its embedding;
  the most similar earlier exchanges are shown to the LLM as background notes.

SQLite is in the standard library and safe for several processes (Ray Serve replicas)
on every OS.
"""
from __future__ import annotations

import hashlib
import json
import sqlite3
import time
from contextlib import closing
from pathlib import Path
from typing import Any, Optional

import numpy as np

SCHEMA = """
CREATE TABLE IF NOT EXISTS answers (
    key TEXT PRIMARY KEY, fingerprint TEXT, settings TEXT, question TEXT,
    vector BLOB, result TEXT, created REAL);
CREATE INDEX IF NOT EXISTS answers_fp ON answers(fingerprint, settings);
CREATE TABLE IF NOT EXISTS turns (
    id INTEGER PRIMARY KEY AUTOINCREMENT, session TEXT, question TEXT, answer TEXT,
    vector BLOB, created REAL);
CREATE INDEX IF NOT EXISTS turns_session ON turns(session, id);
"""


def normalise_question(q: str) -> str:
    return " ".join(q.lower().split()).rstrip("?!. ")


class Memory:
    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(self._connect()) as db, db:
            db.executescript(SCHEMA)

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(str(self.path), timeout=30)

    # ---- answer cache -------------------------------------------------------------
    @staticmethod
    def key(fingerprint: str, settings: str, question: str) -> str:
        raw = f"{fingerprint}\n{settings}\n{normalise_question(question)}"
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    def get_answer(self, fingerprint: str, settings: str, question: str) -> Optional[dict]:
        with closing(self._connect()) as db:
            row = db.execute("SELECT result FROM answers WHERE key = ?",
                             (self.key(fingerprint, settings, question),)).fetchone()
        return json.loads(row[0]) if row else None

    def get_similar_answer(self, fingerprint: str, settings: str, vector: np.ndarray,
                           threshold: float) -> Optional[tuple[dict, float, str]]:
        with closing(self._connect()) as db:
            rows = db.execute("SELECT question, vector, result FROM answers WHERE fingerprint = ? "
                              "AND settings = ? AND vector IS NOT NULL", (fingerprint, settings)).fetchall()
        best = None
        v = np.asarray(vector, dtype=np.float32)
        for question, blob, result in rows:
            other = np.frombuffer(blob, dtype=np.float32)
            if other.shape != v.shape:
                continue
            sim = float(other @ v)
            if sim >= threshold and (best is None or sim > best[1]):
                best = (json.loads(result), sim, question)
        return best

    def put_answer(self, fingerprint: str, settings: str, question: str, result: dict,
                   vector: Optional[np.ndarray] = None) -> None:
        blob = None if vector is None else np.asarray(vector, dtype=np.float32).tobytes()
        with closing(self._connect()) as db, db:
            db.execute("INSERT OR REPLACE INTO answers VALUES (?, ?, ?, ?, ?, ?, ?)",
                       (self.key(fingerprint, settings, question), fingerprint, settings, question,
                        blob, json.dumps(result, ensure_ascii=False, default=str), time.time()))

    def purge_answers(self, keep_fingerprint: Optional[str] = None) -> int:
        """Drop cached answers of other document versions (all when None)."""
        with closing(self._connect()) as db, db:
            if keep_fingerprint is None:
                cur = db.execute("DELETE FROM answers")
            else:
                cur = db.execute("DELETE FROM answers WHERE fingerprint != ?", (keep_fingerprint,))
            return cur.rowcount

    # ---- conversation memory --------------------------------------------------------
    def history(self, session: str, turns: int) -> list[dict[str, str]]:
        if turns <= 0:
            return []
        with closing(self._connect()) as db:
            rows = db.execute("SELECT question, answer FROM turns WHERE session = ? ORDER BY id DESC "
                              "LIMIT ?", (session, turns)).fetchall()
        return [{"question": q, "answer": a} for q, a in reversed(rows)]

    def add_turn(self, session: str, question: str, answer: str,
                 vector: Optional[np.ndarray] = None) -> None:
        blob = None if vector is None else np.asarray(vector, dtype=np.float32).tobytes()
        with closing(self._connect()) as db, db:
            db.execute("INSERT INTO turns (session, question, answer, vector, created) VALUES (?, ?, ?, ?, ?)",
                       (session, question, answer, blob, time.time()))

    def clear_session(self, session: Optional[str] = None) -> int:
        with closing(self._connect()) as db, db:
            if session is None:
                return db.execute("DELETE FROM turns").rowcount
            return db.execute("DELETE FROM turns WHERE session = ?", (session,)).rowcount

    def recall(self, vector: np.ndarray, top: int = 2, min_similarity: float = 0.6,
               exclude_session: Optional[str] = None) -> list[dict[str, Any]]:
        """Most similar earlier exchanges from any session (long-term memory)."""
        with closing(self._connect()) as db:
            rows = db.execute("SELECT session, question, answer, vector FROM turns "
                              "WHERE vector IS NOT NULL").fetchall()
        v = np.asarray(vector, dtype=np.float32)
        scored = []
        for session, q, a, blob in rows:
            if exclude_session is not None and session == exclude_session:
                continue
            other = np.frombuffer(blob, dtype=np.float32)
            if other.shape == v.shape:
                sim = float(other @ v)
                if sim >= min_similarity:
                    scored.append({"question": q, "answer": a, "similarity": round(sim, 3)})
        scored.sort(key=lambda d: -d["similarity"])
        return scored[:top]
