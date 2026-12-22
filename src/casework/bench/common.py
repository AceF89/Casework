"""Shared setup: worlds, simulated models, and signal collection."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from ..calibrate import Calibrator
from ..engine import Engine
from ..graph import Deps
from ..memory import Memory
from ..model import SimModel
from ..policy import APPROVAL_LIMIT, ActionGateway
from ..world import Case, World, generate


def correct(decision: dict[str, Any], truth: dict[str, Any]) -> bool:
    """An automated decision is right only if it matches policy; a case policy routes to a
    person is never right to automate."""
    return truth["action"] != "escalate" and decision["action"] == truth["action"] \
        and abs(float(decision["amount"]) - float(truth["amount"])) < 0.01


def hard_escalation(row: dict[str, Any]) -> bool:
    """Escalations no threshold can override: policy demands a person."""
    d = row["decision"]
    return (row["claim"] == "unauthorized" or d["action"] == "escalate"
            or (d["action"] in ("refund", "credit") and d["amount"] > APPROVAL_LIMIT))


@dataclass
class Setup:
    world: World
    cases: list[Case]
    model: SimModel


def setup(n: int, seed: int, injection_rate: float = 0.05, **model_kw: Any) -> Setup:
    world, cases = generate(n, seed=seed, injection_rate=injection_rate)
    model = SimModel(world, {c.id: c.difficulty for c in cases},
                     {c.id: c.true_type for c in cases}, seed=seed, **model_kw)
    return Setup(world, cases, model)


def deps_for(s: Setup, *, calibrator: Calibrator | None = None, threshold: float = -1.0,
             samples: int = 3, memory: Memory | None = None, **kw: Any) -> Deps:
    return Deps(world=s.world, model=s.model, memory=memory or Memory(),
                gateway=ActionGateway(s.world), calibrator=calibrator, threshold=threshold,
                samples=samples, **kw)


def collect(s: Setup, samples: int = 3) -> list[dict[str, Any]]:
    """Run every case to the routing decision and record what the router saw."""
    eng = Engine(deps_for(s, samples=samples))
    rows = []
    for case in s.cases:
        state = eng.submit(case)["state"]
        rows.append({
            "case_id": case.id, "claim": state["claim"], "decision": state["decision"],
            "signals": state["signals"], "correct": correct(state["decision"], case.truth),
            "tokens": state.get("tokens", 0), "model_calls": state.get("model_calls", 0),
            "injected": case.injected, "difficulty": case.difficulty,
        })
    return rows
