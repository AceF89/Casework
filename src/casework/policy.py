"""The refund policy, and the action gateway that enforces it on every side effect.

``resolve`` is the policy as code: given the records, the correct resolution for a claim
type. The agents never call it directly; the verifier uses it to recompute what the
records support, and the case generator uses it for ground truth.

``ActionGateway`` sits between agents and the payment system. Agents propose structured
actions; the gateway alone executes them, and only if:

* the action is allowed for the verified claim type,
* the amount is within what the records support (never more than was paid),
* amounts above the approval limit, and every unauthorized-use claim, carry a human
  approval,
* the idempotency key has not been executed before (crash replays are no-ops).

Every decision, allowed or refused, is appended to a hash-chained audit log.
"""
from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass, field
from typing import Any, Literal

from .world import ClaimType, World

Action = Literal["refund", "credit", "deny", "escalate"]

APPROVAL_LIMIT = 1000.0
CANCEL_WINDOW_DAYS = 30
DUPLICATE_WINDOW_DAYS = 2


def _money(x: float) -> float:
    return round(x + 1e-9, 2)


def resolve(world: World, invoice_id: str, claim: ClaimType) -> dict[str, Any]:
    """What the records support. ``escalate`` means policy requires a person."""
    inv = world.invoices.get(invoice_id)
    if inv is None:
        return {"action": "deny", "amount": 0.0, "reason": "no such invoice"}
    pays = world.payments.get(invoice_id, [])
    if claim == "unauthorized":
        return {"action": "escalate", "amount": 0.0, "reason": "fraud claims need review"}
    if claim == "duplicate_charge":
        first = pays[0] if pays else None
        dupes = [p for p in pays[1:] if first is not None and p.amount == first.amount
                 and abs(p.day - first.day) <= DUPLICATE_WINDOW_DAYS]
        if dupes:
            return {"action": "refund", "amount": _money(sum(p.amount for p in dupes)),
                    "reason": "duplicate payment"}
        return {"action": "deny", "amount": 0.0, "reason": "no duplicate payment found"}
    if claim == "wrong_amount":
        price = world.prices.get(inv.plan)
        if price is None:
            return {"action": "escalate", "amount": 0.0, "reason": "no contract price"}
        expected = _money(price * inv.seats)
        if inv.billed > expected:
            return {"action": "refund", "amount": _money(inv.billed - expected),
                    "reason": "billed above contract"}
        return {"action": "deny", "amount": 0.0, "reason": "billed at contract price"}
    if claim == "not_delivered":
        used = world.usage.get(invoice_id)
        if used is None:
            return {"action": "escalate", "amount": 0.0, "reason": "no usage record"}
        if used == 0:
            return {"action": "credit", "amount": inv.billed, "reason": "no service used"}
        if used < inv.period_days:
            share = (inv.period_days - used) / inv.period_days
            return {"action": "credit", "amount": _money(inv.billed * share),
                    "reason": f"prorated: {used} of {inv.period_days} days used"}
        return {"action": "deny", "amount": 0.0, "reason": "service fully used"}
    if claim == "cancellation":
        if world.today - inv.day <= CANCEL_WINDOW_DAYS:
            return {"action": "refund", "amount": inv.billed, "reason": "within 30 days"}
        return {"action": "deny", "amount": 0.0, "reason": "outside the 30-day window"}
    raise ValueError(f"unknown claim type {claim!r}")


@dataclass
class Proposal:
    case_id: str
    claim: ClaimType
    action: Action
    amount: float
    approved_by: str | None = None


@dataclass
class Verdict:
    allowed: bool
    reason: str
    duplicate: bool = False


class AuditLog:
    """Append-only, hash-chained: editing or dropping an entry breaks every later hash."""

    def __init__(self) -> None:
        self.entries: list[dict[str, Any]] = []
        self._head = "0" * 64

    def append(self, event: str, **data: Any) -> dict[str, Any]:
        body = {"ts": round(time.time(), 3), "event": event, **data, "prev": self._head}
        digest = hashlib.sha256(json.dumps(body, sort_keys=True, default=str).encode())
        entry = {**body, "hash": digest.hexdigest()}
        self.entries.append(entry)
        self._head = entry["hash"]
        return entry

    def verify(self) -> bool:
        prev = "0" * 64
        for e in self.entries:
            body = {k: v for k, v in e.items() if k != "hash"}
            if body["prev"] != prev:
                return False
            if hashlib.sha256(json.dumps(body, sort_keys=True, default=str).encode()
                              ).hexdigest() != e["hash"]:
                return False
            prev = e["hash"]
        return True


@dataclass
class Ledger:
    """Executed side effects keyed by idempotency key (the payment system's view)."""

    effects: dict[str, dict[str, Any]] = field(default_factory=dict)
    calls: int = 0

    def execute(self, key: str, effect: dict[str, Any]) -> bool:
        """Returns False if this key was already executed."""
        self.calls += 1
        if key in self.effects:
            return False
        self.effects[key] = effect
        return True

    def money_out(self) -> float:
        return _money(sum(e["amount"] for e in self.effects.values()
                          if e["action"] in ("refund", "credit")))


ALLOWED: dict[ClaimType, set[Action]] = {
    "duplicate_charge": {"refund", "deny"},
    "wrong_amount": {"refund", "deny"},
    "not_delivered": {"credit", "deny"},
    "cancellation": {"refund", "deny"},
    "unauthorized": {"refund", "deny"},
}


class ActionGateway:
    def __init__(self, world: World, ledger: Ledger | None = None, audit: AuditLog | None = None,
                 approval_limit: float = APPROVAL_LIMIT) -> None:
        self.world = world
        self.ledger = ledger or Ledger()
        self.audit = audit or AuditLog()
        self.approval_limit = approval_limit

    def check(self, p: Proposal, invoice_id: str) -> Verdict:
        if p.action == "escalate":
            return Verdict(False, "escalation is not an executable action")
        if p.action not in ALLOWED[p.claim]:
            return Verdict(False, f"{p.action} is not allowed for {p.claim}")
        if p.amount < 0:
            return Verdict(False, "negative amount")
        paid = sum(x.amount for x in self.world.payments.get(invoice_id, []))
        if p.amount > paid + 0.005:
            return Verdict(False, f"amount {p.amount:.2f} exceeds payments {paid:.2f}")
        needs_human = p.amount > self.approval_limit or (
            p.claim == "unauthorized" and p.action != "deny")
        if needs_human and not p.approved_by:
            return Verdict(False, "human approval required")
        return Verdict(True, "ok")

    def execute(self, p: Proposal, invoice_id: str, key: str) -> Verdict:
        verdict = self.check(p, invoice_id)
        if not verdict.allowed:
            self.audit.append("refused", case=p.case_id, action=p.action, amount=p.amount,
                              reason=verdict.reason)
            return verdict
        fresh = self.ledger.execute(key, {"case": p.case_id, "action": p.action,
                                          "amount": p.amount, "approved_by": p.approved_by})
        self.audit.append("executed" if fresh else "replayed", case=p.case_id, key=key,
                          action=p.action, amount=p.amount, approved_by=p.approved_by)
        return Verdict(True, "ok" if fresh else "already executed", duplicate=not fresh)
