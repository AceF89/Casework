"""Durability: workers die after paying out, before the checkpoint.

300 cases; on 30% of them the worker process dies right after the payment call returns
and before the workflow records it, the worst moment. A *new* engine (another process)
opens the same SQLite checkpoint database and recovers every interrupted run. Escalated
cases are answered by a simulated reviewer and resumed the same way.

The naive variant derives a fresh idempotency key per attempt, as code that generates a
request id inside the step does; Casework derives it from the case and the action.
"""
from __future__ import annotations

import random
import sqlite3
import tempfile
from pathlib import Path
from typing import Any

from langgraph.checkpoint.sqlite import SqliteSaver

from ..engine import Engine
from ..graph import CrashError
from ..policy import ActionGateway, AuditLog, Ledger
from .common import deps_for, setup

CASES = 300
CRASH_RATE = 0.3


def _run(idempotent: bool, workdir: Path) -> dict[str, Any]:
    s = setup(CASES, seed=7)
    rng = random.Random(3)
    doomed = {c.id for c in s.cases if rng.random() < CRASH_RATE}
    crashed: set[str] = set()

    def crash(case_id: str, point: str) -> None:
        if case_id in doomed and case_id not in crashed:
            crashed.add(case_id)
            raise CrashError(f"worker died at {point}")

    ledger, audit = Ledger(), AuditLog()
    db = workdir / f"checkpoints-{'idem' if idempotent else 'naive'}.sqlite"

    def engine() -> tuple[Engine, sqlite3.Connection]:
        conn = sqlite3.connect(db, check_same_thread=False)
        deps = deps_for(s, threshold=-1.0, crash=crash, idempotent=idempotent)
        deps.gateway = ActionGateway(s.world, ledger, audit)
        return Engine(deps, SqliteSaver(conn)), conn

    first, conn1 = engine()
    pending_review: list[str] = []
    died: list[str] = []
    for case in s.cases:
        try:
            if first.submit(case)["status"] == "review":
                pending_review.append(case.id)
        except CrashError:
            died.append(case.id)
    conn1.close()

    # A different process picks up: recover the dead runs, then work the review queue.
    second, conn2 = engine()
    for case_id in died:
        if second.recover(case_id)["status"] == "review":
            pending_review.append(case_id)
    truth = {c.id: c for c in s.cases}
    resumed_crashes = 0
    for case_id in pending_review:
        t = truth[case_id].truth
        answer = {"action": t["action"] if t["action"] != "escalate" else "deny",
                  "amount": t["amount"], "reviewer": "reviewer-1"}
        try:
            second.resume(case_id, answer)
        except CrashError:
            resumed_crashes += 1
            second.recover(case_id)
    done = sum(1 for c in s.cases if second.next_node(c.id) == ())
    conn2.close()
    per_case: dict[str, float] = {}
    for e in ledger.effects.values():
        if e["action"] in ("refund", "credit"):
            per_case[e["case"]] = per_case.get(e["case"], 0.0) + e["amount"]
    paid_twice = 0
    overpaid = 0.0
    executions: dict[str, int] = {}
    for e in ledger.effects.values():
        if e["action"] in ("refund", "credit"):
            executions[e["case"]] = executions.get(e["case"], 0) + 1
    for case_id, n in executions.items():
        if n > 1:
            paid_twice += 1
            amount = per_case.get(case_id, 0.0)
            overpaid += amount - amount / n
    return {
        "cases": CASES,
        "worker_deaths": len(died) + resumed_crashes,
        "completed": done,
        "cases_paid_twice": paid_twice,
        "money_paid_twice": round(overpaid, 2),
        "audit_chain_valid": audit.verify(),
    }


def durability() -> dict[str, Any]:
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        return {"crash_rate": CRASH_RATE,
                "rows": {"fresh_key_per_attempt": _run(False, work),
                         "casework": _run(True, work)}}
