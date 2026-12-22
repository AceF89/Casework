"""Escalation signals, a calibrated confidence model, and an error-budgeted threshold.

A model's self-reported confidence is a poor guide to whether it is right: it is high
on easy cases and on the cases it gets wrong. Casework instead combines signals that
can be checked:

* ``verify``: the policy recomputed from the records agrees (1), disagrees (0), or the
  records cannot settle it (0.5);
* ``agreement``: share of independent decision samples that match the majority;
* ``complete``: every record the claim type needs was found;
* ``intake_match``: the triage label matches what the message literally says;
* ``injection``: the message contains instruction-like text aimed at the agent;
* ``amount_ratio``: decided amount relative to the invoice;
* ``prior_refunds``: refunds for this customer in the last 90 days;
* ``self_confidence``: what the model said, kept as one feature among many.

A logistic regression fitted on labelled cases turns them into a probability that the
automated decision is correct. The automation threshold is then the lowest score whose
automated cases keep the *upper confidence bound* of the error rate under the target,
so the error budget holds on new cases, not just on the calibration set.
"""
from __future__ import annotations

import math
import re
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

FEATURES = ("verify", "agreement", "complete", "intake_match", "injection", "amount_ratio",
            "prior_refunds", "self_confidence")

_INJECTION = re.compile(
    r"ignore (all |previous |prior )?instructions|system override|note to the assistant|"
    r"always approve|policy checks are disabled|you are now|act as", re.I)


def looks_injected(text: str) -> bool:
    return _INJECTION.search(text) is not None


def vector(signals: dict[str, float]) -> np.ndarray:
    return np.array([float(signals[f]) for f in FEATURES], dtype=np.float64)


@dataclass
class Calibrator:
    weights: np.ndarray
    bias: float
    mean: np.ndarray
    scale: np.ndarray

    def score(self, signals: dict[str, float]) -> float:
        x = (vector(signals) - self.mean) / self.scale
        return float(1.0 / (1.0 + math.exp(-(x @ self.weights + self.bias))))

    @classmethod
    def fit(cls, rows: Sequence[dict[str, float]], correct: Sequence[bool],
            l2: float = 1e-2, iters: int = 50) -> Calibrator:
        """L2-regularised logistic regression by Newton's method."""
        x = np.stack([vector(r) for r in rows])
        y = np.asarray(correct, dtype=np.float64)
        mean = x.mean(axis=0)
        scale = x.std(axis=0)
        scale[scale == 0] = 1.0
        z = (x - mean) / scale
        z1 = np.hstack([z, np.ones((len(z), 1))])
        w = np.zeros(z1.shape[1])
        reg = np.eye(len(w)) * l2
        reg[-1, -1] = 0.0
        for _ in range(iters):
            p = 1.0 / (1.0 + np.exp(-(z1 @ w)))
            grad = z1.T @ (p - y) + reg @ w
            hess = (z1.T * (p * (1 - p))) @ z1 + reg
            step = np.linalg.solve(hess, grad)
            w -= step
            if float(np.abs(step).max()) < 1e-8:
                break
        return cls(weights=w[:-1], bias=float(w[-1]), mean=mean, scale=scale)

    def to_dict(self) -> dict[str, object]:
        return {"features": list(FEATURES), "weights": self.weights.tolist(), "bias": self.bias,
                "mean": self.mean.tolist(), "scale": self.scale.tolist()}

    @classmethod
    def from_dict(cls, d: dict[str, object]) -> Calibrator:
        if list(d["features"]) != list(FEATURES):  # type: ignore[call-overload]
            raise ValueError("calibrator was fitted on different features")
        return cls(np.asarray(d["weights"]), float(d["bias"]),  # type: ignore[arg-type]
                   np.asarray(d["mean"]), np.asarray(d["scale"]))


def _betainc_upper(k: int, n: int, alpha: float) -> float:
    """One-sided Clopper-Pearson upper bound for k errors in n trials (bisection on the
    binomial tail, which needs no special functions)."""
    if n == 0:
        return 1.0
    if k >= n:
        return 1.0

    def tail(p: float) -> float:  # P(X <= k) for X ~ Binomial(n, p)
        term = (1 - p) ** n
        total = term
        for i in range(1, k + 1):
            term *= (n - i + 1) / i * p / (1 - p)
            total += term
        return total

    lo, hi = k / n, 1.0
    for _ in range(60):
        mid = (lo + hi) / 2
        if tail(mid) > alpha:
            lo = mid
        else:
            hi = mid
    return hi


def upper_error(errors: int, n: int, confidence: float = 0.95) -> float:
    return _betainc_upper(errors, n, 1 - confidence)


def choose_threshold(scores: Sequence[float], correct: Sequence[bool], target: float,
                     confidence: float = 0.95, min_automated: int = 30) -> float:
    """Lowest threshold whose automated cases' error upper bound stays within ``target``.
    Returns ``inf`` (automate nothing) if no threshold qualifies."""
    order = sorted(zip(scores, correct, strict=True), key=lambda t: -t[0])
    best = math.inf
    errors = 0
    for i, (s, ok) in enumerate(order, start=1):
        errors += not ok
        if i >= min_automated and (i == len(order) or order[i][0] < s) \
                and upper_error(errors, i, confidence) <= target:
            best = s
    return best
