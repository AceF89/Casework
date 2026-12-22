"""Operations: reviewer load against the error budget, and the price of self-consistency.

**Reviewer queue.** An 8-hour shift receives 80 disputes an hour. Every escalation
goes to one of three reviewers (about 6 minutes each). Tightening the error budget
escalates more cases, which costs queue time and SLA breaches (30 minutes to first
touch). The table is the trade-off an operations lead chooses from.

**Samples.** Drawing three decision samples triples decision tokens. Is the agreement
signal worth it? Fit and evaluate the calibrated router with one sample and with three.
"""
from __future__ import annotations

import heapq
import random
from typing import Any

from ..calibrate import Calibrator, choose_threshold
from ..stats import quantile
from .common import collect, hard_escalation, setup

SHIFT_H = 8.0
ARRIVALS_PER_H = 80.0
REVIEWERS = 3
REVIEW_MEAN_MIN = 6.0
SLA_MIN = 30.0


def _queue(escalate_share: float, seed: int = 5) -> dict[str, float]:
    rng = random.Random(seed)
    t, arrivals = 0.0, []
    while True:
        t += rng.expovariate(ARRIVALS_PER_H / 60.0)
        if t > SHIFT_H * 60:
            break
        if rng.random() < escalate_share:
            arrivals.append(t)
    free = [0.0] * REVIEWERS
    heapq.heapify(free)
    waits = []
    busy = 0.0
    for a in arrivals:
        start = max(a, heapq.heappop(free))
        dur = rng.expovariate(1 / REVIEW_MEAN_MIN)
        busy += dur
        heapq.heappush(free, start + dur)
        waits.append(start - a)
    n = max(1, len(waits))
    return {"escalations_per_h": round(len(arrivals) / SHIFT_H, 1),
            "reviewer_utilisation": round(busy / (REVIEWERS * SHIFT_H * 60), 3),
            "wait_p50_min": round(quantile(waits, 0.5), 1) if waits else 0.0,
            "wait_p95_min": round(quantile(waits, 0.95), 1) if waits else 0.0,
            "sla_breaches": round(sum(w > SLA_MIN for w in waits) / n, 4)}


def _fit_eval(samples: int) -> tuple[list[dict[str, Any]], Calibrator, list[dict[str, Any]]]:
    cal = collect(setup(1500, seed=1), samples=samples)
    test = collect(setup(3000, seed=2), samples=samples)
    calibrator = Calibrator.fit([r["signals"] for r in cal], [r["correct"] for r in cal])
    for r in cal + test:
        r["score"] = calibrator.score(r["signals"])
    return cal, calibrator, test


def _automation(cal: list[dict[str, Any]], test: list[dict[str, Any]],
                target: float) -> tuple[float, float]:
    eligible = [r for r in cal if not hard_escalation(r)]
    t = choose_threshold([r["score"] for r in eligible], [r["correct"] for r in eligible],
                         target)
    auto = [r for r in test if not hard_escalation(r) and r["score"] >= t]
    err = sum(not r["correct"] for r in auto) / len(auto) if auto else 0.0
    return len(auto) / len(test), err


def operations() -> dict[str, Any]:
    cal3, _, test3 = _fit_eval(3)
    cal1, _, test1 = _fit_eval(1)
    queue = {}
    for target in (0.005, 0.01, 0.02, 0.05):
        automated, err = _automation(cal3, test3, target)
        queue[f"{target:.1%}"] = {"automated": round(automated, 4),
                                  "error_when_automated": round(err, 4),
                                  **_queue(1 - automated)}
    samples = {}
    for name, cal, test in (("one_sample", cal1, test1), ("three_samples", cal3, test3)):
        automated, err = _automation(cal, test, 0.01)
        samples[name] = {"automated": round(automated, 4), "error_when_automated": round(err, 4),
                         "tokens_per_case": round(sum(r["tokens"] for r in test) / len(test)),
                         "model_calls_per_case": round(
                             sum(r["model_calls"] for r in test) / len(test), 2)}
    return {"shift_h": SHIFT_H, "arrivals_per_h": ARRIVALS_PER_H, "reviewers": REVIEWERS,
            "review_mean_min": REVIEW_MEAN_MIN, "sla_min": SLA_MIN,
            "queue": queue, "samples": samples}
