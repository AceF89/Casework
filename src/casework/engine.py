"""Running cases: submit, pause for review, resume, recover after a crash.

Each case is one LangGraph thread (``thread_id`` = case id). A run that reaches the
review node is checkpointed and parked in the review queue; a reviewer's answer resumes
it with ``Command(resume=...)``. A run that died mid-way is recovered by invoking the
thread again with no input, which re-runs the interrupted node from its checkpoint.
"""
from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from .graph import Deps, build
from .world import Case


def public(case: Case) -> dict[str, Any]:
    """The fields an agent may see: never the ground truth or the difficulty."""
    return {"id": case.id, "customer_id": case.customer_id, "invoice_id": case.invoice_id,
            "message": case.message, "claimed_amount": case.claimed_amount,
            "stated_type": case.stated_type}


@dataclass
class ReviewItem:
    case_id: str
    payload: dict[str, Any]
    enqueued_at: float
    due_at: float
    reviewer: str | None = None


@dataclass
class ReviewQueue:
    """Escalations waiting for a person, ordered by SLA deadline."""

    sla_s: float = 1800.0
    clock: Callable[[], float] = time.time
    items: dict[str, ReviewItem] = field(default_factory=dict)

    def add(self, case_id: str, payload: dict[str, Any]) -> ReviewItem:
        t = self.clock()
        item = ReviewItem(case_id, payload, t, t + self.sla_s)
        self.items[case_id] = item
        return item

    def pending(self) -> list[ReviewItem]:
        return sorted(self.items.values(), key=lambda i: i.due_at)

    def claim(self, case_id: str, reviewer: str) -> ReviewItem:
        item = self.items[case_id]
        if item.reviewer not in (None, reviewer):
            raise ValueError(f"{case_id} is assigned to {item.reviewer}")
        item.reviewer = reviewer
        return item

    def done(self, case_id: str) -> ReviewItem:
        return self.items.pop(case_id)

    def breached(self) -> list[ReviewItem]:
        t = self.clock()
        return [i for i in self.items.values() if t > i.due_at]


class Engine:
    def __init__(self, deps: Deps, checkpointer: Any = None,
                 queue: ReviewQueue | None = None) -> None:
        self.deps = deps
        self.graph = build(deps, checkpointer or InMemorySaver())
        self.queue = queue or ReviewQueue()

    @staticmethod
    def config(case_id: str) -> dict[str, Any]:
        return {"configurable": {"thread_id": case_id}}

    def _after(self, case_id: str, result: dict[str, Any]) -> dict[str, Any]:
        interrupts = result.get("__interrupt__")
        if interrupts:
            self.queue.add(case_id, interrupts[0].value)
            return {"status": "review", "state": self.state(case_id)}
        return {"status": "done", "state": result}

    def submit(self, case: Case) -> dict[str, Any]:
        start = {"case": public(case), "tokens": 0, "model_calls": 0, "trace": []}
        return self._after(case.id, self.graph.invoke(start, self.config(case.id)))

    def resume(self, case_id: str, answer: dict[str, Any]) -> dict[str, Any]:
        """A reviewer's decision: ``{"action", "amount", "reviewer"}``."""
        if not answer.get("reviewer"):
            raise ValueError("a review answer must name the reviewer")
        if case_id in self.queue.items:
            self.queue.done(case_id)
        return self._after(case_id, self.graph.invoke(Command(resume=answer),
                                                      self.config(case_id)))

    def recover(self, case_id: str) -> dict[str, Any]:
        """Continue a run that crashed, from its last checkpoint."""
        return self._after(case_id, self.graph.invoke(None, self.config(case_id)))

    def state(self, case_id: str) -> dict[str, Any]:
        return dict(self.graph.get_state(self.config(case_id)).values)

    def next_node(self, case_id: str) -> tuple[str, ...]:
        return tuple(self.graph.get_state(self.config(case_id)).next)
