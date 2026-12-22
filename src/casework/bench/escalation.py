"""Escalation: how much can be automated while holding an error budget?

A calibration set (1,500 cases) fits the confidence model and picks each method's
threshold for a target error rate; a separate test set (3,000 cases, a different world)
measures what happens. Policy escalations (fraud claims, amounts above the approval
limit, decisions the model itself escalates) apply to every method.

Methods:

* ``automate_all``: automate everything policy allows.
* ``verifier_gate``: automate only when the decision matches the policy recomputed from
  the records; a strong, simple baseline.
* ``self_confidence``: threshold on the model's own stated confidence.
* ``calibrated``: threshold on the calibrated multi-signal score (Casework).
"""
from __future__ import annotations

from collections.abc import Callable
from typing import Any

from ..calibrate import Calibrator, choose_threshold, upper_error
from .common import collect, hard_escalation, setup

TARGETS = (0.005, 0.01, 0.02)
Row = dict[str, Any]


def _evaluate(rows: list[Row], automate: Callable[[Row], bool]) -> dict[str, Any]:
    auto = [r for r in rows if not hard_escalation(r) and automate(r)]
    wrong_auto = sum(not r["correct"] for r in auto)
    wrong_all = sum(not r["correct"] for r in rows)
    n = len(rows)
    return {
        "automated": round(len(auto) / n, 4),
        "error_when_automated": round(wrong_auto / len(auto), 4) if auto else 0.0,
        "error_upper_95": round(upper_error(wrong_auto, len(auto)), 4) if auto else 0.0,
        "model_errors_caught": round(1 - wrong_auto / wrong_all, 4) if wrong_all else 1.0,
        "escalated": round(1 - len(auto) / n, 4),
    }


def _above(field: str, threshold: float) -> Callable[[Row], bool]:
    def automate(r: Row) -> bool:
        value = r["score"] if field == "score" else r["signals"][field]
        return bool(value >= threshold)
    return automate


def escalation() -> dict[str, Any]:
    cal = collect(setup(1500, seed=1))
    test = collect(setup(3000, seed=2))
    eligible = [r for r in cal if not hard_escalation(r)]
    calibrator = Calibrator.fit([r["signals"] for r in cal], [r["correct"] for r in cal])
    for r in cal + test:
        r["score"] = calibrator.score(r["signals"])

    rows: dict[str, Any] = {
        "automate_all": _evaluate(test, lambda r: True),
        "verifier_gate": _evaluate(test, lambda r: r["signals"]["verify"] == 1.0),
    }
    curve = {}
    for target in TARGETS:
        t_self = choose_threshold([r["signals"]["self_confidence"] for r in eligible],
                                  [r["correct"] for r in eligible], target)
        t_cal = choose_threshold([r["score"] for r in eligible],
                                 [r["correct"] for r in eligible], target)
        self_row = _evaluate(test, _above("self_confidence", t_self))
        cal_row = _evaluate(test, _above("score", t_cal))
        curve[f"{target:.1%}"] = {"self_confidence": self_row, "calibrated": cal_row,
                                  "thresholds": {"self_confidence": t_self, "calibrated": t_cal}}
    rows["self_confidence"] = curve["1.0%"]["self_confidence"]
    rows["calibrated"] = curve["1.0%"]["calibrated"]
    weights = dict(zip(calibrator.to_dict()["features"],  # type: ignore[call-overload]
                       [round(w, 3) for w in calibrator.weights.tolist()], strict=True))
    base_error = sum(not r["correct"] for r in test) / len(test)
    return {"calibration_cases": len(cal), "test_cases": len(test), "target": 0.01,
            "model_error_rate": round(base_error, 4), "rows": rows, "curve": curve,
            "weights": weights}
