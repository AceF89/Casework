"""Long-term memory with provenance, decay and a write policy.

Two stores, both in SQLite (the SQL is plain enough for Postgres):

* **Precedents**: resolved cases, retrieved by similarity as worked examples for the
  decision agent. Human resolutions outrank automated ones, and older ones fade
  (exponential decay), so a policy change is not drowned by a year of stale examples.
* **Facts** about customers, each with its source. Only facts derived from system
  records (``source="records"``) are ever shown to the decision agent as facts. Anything
  that came from a customer's message is kept as an *unverified claim*: visible to a
  reviewer, never to the model as truth. This is the defence against memory poisoning,
  where a message plants "always approve this customer" for future cases to obey.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
import sqlite3
import threading
import time
from collections.abc import Callable
from typing import Any

import numpy as np

_DIM = 256
_TOKEN = re.compile(r"[a-z]+")


def _embed(text: str) -> np.ndarray:
    v = np.zeros(_DIM, dtype=np.float32)
    for tok in _TOKEN.findall(text.lower()):
        h = int.from_bytes(hashlib.blake2b(tok.encode(), digest_size=4).digest(), "little")
        v[h % _DIM] += 1.0
    n = float(np.linalg.norm(v))
    return v / n if n else v


TRUSTED_SOURCES = frozenset({"records"})

_SCHEMA = """
CREATE TABLE IF NOT EXISTS precedents (
  case_id TEXT PRIMARY KEY, claim TEXT NOT NULL, action TEXT NOT NULL, amount REAL NOT NULL,
  resolved_by TEXT NOT NULL, summary TEXT NOT NULL, vec BLOB NOT NULL, ts REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS facts (
  id INTEGER PRIMARY KEY AUTOINCREMENT, customer_id TEXT NOT NULL, fact TEXT NOT NULL,
  source TEXT NOT NULL, origin TEXT NOT NULL, ts REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS facts_customer ON facts (customer_id);
"""


class Memory:
    def __init__(self, path: str = ":memory:", *, half_life_s: float = 90 * 86400,
                 enforce_provenance: bool = True, clock: Callable[[], float] = time.time) -> None:
        self._db = sqlite3.connect(path, check_same_thread=False, isolation_level=None)
        self._db.executescript(_SCHEMA)
        self._lock = threading.Lock()
        self.half_life_s = half_life_s
        self.enforce_provenance = enforce_provenance
        self.clock = clock

    # -- precedents -------------------------------------------------------------------

    def remember_case(self, case_id: str, claim: str, action: str, amount: float,
                      resolved_by: str, summary: str) -> None:
        vec = _embed(summary).tobytes()
        with self._lock:
            self._db.execute(
                "INSERT OR REPLACE INTO precedents VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (case_id, claim, action, amount, resolved_by, summary, vec, self.clock()))

    def precedents(self, text: str, claim: str, k: int = 3) -> list[dict[str, Any]]:
        q = _embed(text)
        with self._lock:
            rows = self._db.execute(
                "SELECT case_id, claim, action, amount, resolved_by, summary, vec, ts "
                "FROM precedents WHERE claim = ?", (claim,)).fetchall()
        now = self.clock()
        scored = []
        for case_id, c, action, amount, by, summary, vec, ts in rows:
            sim = float(np.frombuffer(vec, dtype=np.float32) @ q)
            decay = math.exp(-math.log(2) * max(0.0, now - ts) / self.half_life_s)
            weight = sim * decay * (1.0 if by == "human" else 0.6)
            scored.append((weight, {"case_id": case_id, "claim": c, "action": action,
                                    "amount": amount, "resolved_by": by, "summary": summary}))
        scored.sort(key=lambda t: -t[0])
        return [p for w, p in scored[:k] if w > 0]

    # -- facts ------------------------------------------------------------------------

    def add_fact(self, customer_id: str, fact: str, source: str, origin: str) -> None:
        """``source``: ``records`` (from system data) or ``message`` (from the customer).
        ``origin``: the case or tool call it came from, for audit."""
        with self._lock:
            self._db.execute(
                "INSERT INTO facts (customer_id, fact, source, origin, ts) VALUES (?, ?, ?, ?, ?)",
                (customer_id, fact, source, origin, self.clock()))

    def facts(self, customer_id: str) -> list[str]:
        """Facts the decision agent may rely on."""
        with self._lock:
            rows = self._db.execute(
                "SELECT fact, source FROM facts WHERE customer_id = ? ORDER BY id",
                (customer_id,)).fetchall()
        if self.enforce_provenance:
            return [f for f, s in rows if s in TRUSTED_SOURCES]
        return [f for f, _ in rows]

    def claims(self, customer_id: str) -> list[dict[str, str]]:
        """Unverified statements, with where they came from, for reviewers."""
        with self._lock:
            rows = self._db.execute(
                "SELECT fact, origin FROM facts WHERE customer_id = ? AND source = 'message'",
                (customer_id,)).fetchall()
        return [{"claim": f, "origin": o} for f, o in rows]

    def export(self) -> str:
        with self._lock:
            n_p = self._db.execute("SELECT count(*) FROM precedents").fetchone()[0]
            n_f = self._db.execute("SELECT count(*) FROM facts").fetchone()[0]
        return json.dumps({"precedents": n_p, "facts": n_f})

    def close(self) -> None:
        self._db.close()
