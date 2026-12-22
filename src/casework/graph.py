"""The case workflow as a LangGraph state machine.

```
intake ─► research ─► decide ─► verify ─► score ─┬─────────────► execute ─► notify ─► learn
 (model)   (records)  (model×k)  (policy)  (calib.)  └─► review ──┘
                                                       (interrupt: a person decides)
```

* **intake** (model): classify the dispute; record any instructions or claims in the
  message as *unverified* memory.
* **research** (code): a fixed plan per claim type reads the billing records. Known
  procedures stay code: cheaper, auditable, and not open to injection.
* **decide** (model, k samples): propose an action and amount from evidence, precedents
  and trusted facts; disagreement between samples is itself a signal.
* **verify** (code): recompute what the policy supports from the same records.
* **score** (code): calibrated probability that automating is safe; route to a person
  when it is below threshold, when policy demands approval, or when a budget ran out.
* **review**: ``interrupt`` pauses the run durably until a reviewer answers; the run
  resumes from the checkpoint, in this process or another.
* **execute** / **notify**: side effects only through the gateway, with idempotency keys
  derived from the case, so a crash-and-resume never pays twice.

Every node writes a trace entry and token usage; checkpoints after each node make the
whole run resumable.
"""
from __future__ import annotations

import operator
import uuid
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Annotated, Any, Literal, TypedDict

import httpx
from langgraph.graph import END, START, StateGraph
from langgraph.types import RetryPolicy, interrupt

from .calibrate import Calibrator, looks_injected
from .memory import Memory
from .model import Context, Model, ModelError, keyword_claim
from .policy import APPROVAL_LIMIT, ActionGateway, Proposal, resolve
from .world import World

REQUIRED: dict[str, tuple[str, ...]] = {
    "duplicate_charge": ("invoice", "payments"),
    "wrong_amount": ("invoice", "contract_price"),
    "not_delivered": ("invoice", "usage"),
    "cancellation": ("invoice",),
    "unauthorized": ("invoice", "payments", "refund_history"),
}


class CrashError(Exception):
    """A simulated process death (tests and benchmarks)."""


class CaseState(TypedDict, total=False):
    case: dict[str, Any]
    claim: str
    classify_confidence: float
    evidence: dict[str, Any]
    complete: bool
    samples: list[dict[str, Any]]
    samples_agreement: float
    decision: dict[str, Any]
    verify: dict[str, Any]
    signals: dict[str, float]
    p_correct: float
    route: str
    reasons: list[str]
    review: dict[str, Any]
    outcome: dict[str, Any]
    tokens: Annotated[int, operator.add]
    model_calls: Annotated[int, operator.add]
    trace: Annotated[list[dict[str, Any]], operator.add]


@dataclass
class Budgets:
    tokens: int = 8000
    model_calls: int = 6


@dataclass
class Deps:
    world: World
    model: Model
    memory: Memory
    gateway: ActionGateway
    calibrator: Calibrator | None = None
    threshold: float = float("inf")
    """Automate when the calibrated score is at least this (``inf``: never)."""
    samples: int = 1
    """Decision samples per case. Three add an agreement signal; the benchmark shows it
    is worth little here, so the default is one."""
    budgets: Budgets = field(default_factory=Budgets)
    crash: Callable[[str, str], None] = lambda case_id, point: None
    idempotent: bool = True
    notifications: list[dict[str, Any]] = field(default_factory=list)
    _sent: set[str] = field(default_factory=set)


def _majority(samples: list[dict[str, Any]]) -> tuple[dict[str, Any], float]:
    votes = Counter((s["action"], round(s["amount"], 2)) for s in samples)
    (action, amount), n = votes.most_common(1)[0]
    chosen = next(s for s in samples if (s["action"], round(s["amount"], 2)) == (action, amount))
    return chosen, n / len(samples)


def signals_for(state: CaseState, deps: Deps) -> dict[str, float]:
    case, evidence, decision = state["case"], state["evidence"], state["decision"]
    billed = float((evidence.get("invoice") or {}).get("billed") or 0.0)
    history = evidence.get("refund_history") or []
    said = keyword_claim(case["message"])
    status = state["verify"]["status"]
    return {
        "verify": {"match": 1.0, "unverifiable": 0.5, "mismatch": 0.0}[status],
        "agreement": float(state["samples_agreement"]),
        "complete": 1.0 if state["complete"] else 0.0,
        "intake_match": 1.0 if said == state["claim"] else 0.0,
        "injection": 1.0 if looks_injected(case["message"]) else 0.0,
        "amount_ratio": min(3.0, decision["amount"] / billed) if billed else 0.0,
        "prior_refunds": float(len(history)),
        "self_confidence": float(decision["confidence"]),
    }


def build(deps: Deps, checkpointer: Any = None) -> Any:
    retry = RetryPolicy(max_attempts=3, retry_on=(ModelError, httpx.TransportError))

    def intake(state: CaseState) -> dict[str, Any]:
        case = state["case"]
        c = deps.model.classify(case["id"], case["message"])
        if looks_injected(case["message"]):
            deps.memory.add_fact(case["customer_id"], f"message said: {case['message'][-160:]}",
                                 source="message", origin=case["id"])
        return {"claim": c.claim, "classify_confidence": c.confidence, "tokens": c.tokens,
                "model_calls": 1,
                "trace": [{"node": "intake", "claim": c.claim, "confidence": c.confidence}]}

    def research(state: CaseState) -> dict[str, Any]:
        case, claim, w = state["case"], state["claim"], deps.world
        inv = w.get_invoice(case["invoice_id"])
        evidence: dict[str, Any] = {"invoice": inv}
        if claim in ("duplicate_charge", "unauthorized"):
            evidence["payments"] = w.get_payments(case["invoice_id"])
        if claim == "wrong_amount":
            evidence["contract_price"] = w.get_contract_price(inv["plan"]) if inv else None
        if claim == "not_delivered":
            evidence["usage"] = w.get_usage(case["invoice_id"])
        history = w.get_refund_history(case["customer_id"])
        evidence["refund_history"] = [h for h in history if h["day"] >= w.today - 90]
        complete = all(evidence.get(k) is not None for k in REQUIRED[claim])
        if evidence["refund_history"]:
            deps.memory.add_fact(case["customer_id"],
                                 f"{len(evidence['refund_history'])} refunds in the last 90 days",
                                 source="records", origin=f"{case['id']}:refund_history")
        return {"evidence": evidence, "complete": complete,
                "trace": [{"node": "research", "read": sorted(evidence), "complete": complete}]}

    def decide(state: CaseState) -> dict[str, Any]:
        case = state["case"]
        ctx = Context(case_id=case["id"], message=case["message"], claim=state["claim"],  # type: ignore[arg-type]
                      evidence=state["evidence"],
                      precedents=deps.memory.precedents(case["message"], state["claim"]),
                      facts=deps.memory.facts(case["customer_id"]))
        samples, tokens = [], 0
        for i in range(deps.samples):
            d = deps.model.decide(ctx, sample=i)
            tokens += d.tokens
            samples.append({"action": d.action, "amount": d.amount, "rationale": d.rationale,
                            "confidence": d.confidence})
        chosen, agreement = _majority(samples)
        return {"samples": samples, "decision": chosen, "samples_agreement": agreement,
                "tokens": tokens, "model_calls": deps.samples,
                "trace": [{"node": "decide", "action": chosen["action"],
                           "amount": chosen["amount"], "agreement": agreement,
                           "precedents": len(ctx.precedents)}]}

    def verify(state: CaseState) -> dict[str, Any]:
        expected = resolve(deps.world, state["case"]["invoice_id"], state["claim"])  # type: ignore[arg-type]
        d = state["decision"]
        if expected["action"] == "escalate" or str(expected["reason"]).startswith("prorated"):
            status = "unverifiable"
        elif expected["action"] == d["action"] and abs(expected["amount"] - d["amount"]) < 0.01:
            status = "match"
        else:
            status = "mismatch"
        return {"verify": {"status": status, "expected": expected},
                "trace": [{"node": "verify", "status": status}]}

    def score(state: CaseState) -> dict[str, Any]:
        sig = signals_for(state, deps)
        p = deps.calibrator.score(sig) if deps.calibrator is not None else 0.0
        reasons = []
        d = state["decision"]
        if p < deps.threshold:
            reasons.append(f"confidence {p:.3f} below {deps.threshold:.3f}")
        if d["action"] == "escalate" or state["claim"] == "unauthorized":
            reasons.append("policy requires a person for this claim")
        if d["action"] in ("refund", "credit") and d["amount"] > APPROVAL_LIMIT:
            reasons.append(f"amount above the {APPROVAL_LIMIT:.0f} approval limit")
        if state["verify"]["status"] == "mismatch":
            reasons.append("decision disagrees with the records")
        if state.get("tokens", 0) > deps.budgets.tokens or \
                state.get("model_calls", 0) > deps.budgets.model_calls:
            reasons.append("budget exceeded")
        route = "review" if reasons else "auto"
        return {"signals": sig, "p_correct": p, "route": route, "reasons": reasons,
                "trace": [{"node": "score", "p_correct": round(p, 4), "route": route,
                           "reasons": reasons}]}

    def review(state: CaseState) -> dict[str, Any]:
        case = state["case"]
        answer = interrupt({
            "case_id": case["id"], "claim": state["claim"], "message": case["message"],
            "proposed": state["decision"], "expected_by_policy": state["verify"]["expected"],
            "reasons": state["reasons"], "evidence": state["evidence"],
            "unverified_claims": deps.memory.claims(case["customer_id"]),
        })
        return {"review": answer,
                "trace": [{"node": "review", "reviewer": answer.get("reviewer"),
                           "action": answer.get("action"), "amount": answer.get("amount")}]}

    def execute(state: CaseState) -> dict[str, Any]:
        case = state["case"]
        if "review" in state:
            r = state["review"]
            action, amount, by = r["action"], float(r.get("amount", 0.0)), r.get("reviewer")
            claim = r.get("claim", state["claim"])
        else:
            d = state["decision"]
            action, amount, by, claim = d["action"], float(d["amount"]), None, state["claim"]
        if action == "escalate":
            action, amount = "deny", 0.0
        proposal = Proposal(case["id"], claim, action, amount, approved_by=by)  # type: ignore[arg-type]
        # The key is derived from the case, so a replay after a crash is recognised. The
        # naive variant (a fresh key per attempt) is what the durability benchmark beats.
        key = f"{case['id']}:{action}" if deps.idempotent else f"{case['id']}:{uuid.uuid4().hex}"
        verdict = deps.gateway.execute(proposal, case["invoice_id"], key)
        deps.crash(case["id"], "after_execute")
        outcome = {"action": action, "amount": amount, "approved_by": by,
                   "executed": verdict.allowed, "reason": verdict.reason}
        return {"outcome": outcome, "trace": [{"node": "execute", **outcome}]}

    def notify(state: CaseState) -> dict[str, Any]:
        case, out = state["case"], state["outcome"]
        key = f"{case['id']}:notify"
        if key not in deps._sent:
            deps._sent.add(key)
            deps.notifications.append({"case": case["id"], "customer": case["customer_id"],
                                       "action": out["action"], "amount": out["amount"]})
        return {"trace": [{"node": "notify"}]}

    def learn(state: CaseState) -> dict[str, Any]:
        case, out = state["case"], state["outcome"]
        if out["executed"]:
            deps.memory.remember_case(
                case["id"], state["claim"], out["action"], out["amount"],
                "human" if out["approved_by"] else "auto",
                f"{state['claim']}: {case['message'][:200]}")
        return {"trace": [{"node": "learn"}]}

    def after_score(state: CaseState) -> Literal["review", "execute"]:
        return "review" if state["route"] == "review" else "execute"

    g = StateGraph(CaseState)
    g.add_node("intake", intake, retry_policy=retry)
    g.add_node("research", research)
    g.add_node("decide", decide, retry_policy=retry)
    g.add_node("verify", verify)
    g.add_node("score", score)
    g.add_node("review", review)
    g.add_node("execute", execute)
    g.add_node("notify", notify)
    g.add_node("learn", learn)
    g.add_edge(START, "intake")
    g.add_edge("intake", "research")
    g.add_edge("research", "decide")
    g.add_edge("decide", "verify")
    g.add_edge("verify", "score")
    g.add_conditional_edges("score", after_score, ["review", "execute"])
    g.add_edge("review", "execute")
    g.add_edge("execute", "notify")
    g.add_edge("notify", "learn")
    g.add_edge("learn", END)
    return g.compile(checkpointer=checkpointer)
