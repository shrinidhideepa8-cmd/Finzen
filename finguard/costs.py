"""Choose the alert threshold by money, not by accuracy.

For a threshold t, every transaction with risk >= t raises an alert:
  - each alert costs an analyst review            (review_cost, default ₹150)
  - a false alarm also annoys a genuine customer  (friction_cost, default ₹100)
  - a fraud that is alerted is stopped            (we save its amount)
  - a fraud that is missed is lost                (we lose its amount)

Net saving = fraud amount stopped - reviews - friction.
"""
from __future__ import annotations

import numpy as np

REVIEW_COST = 150.0
FRICTION_COST = 100.0


def outcome(risk, is_fraud, amount, t, review_cost=REVIEW_COST, friction_cost=FRICTION_COST) -> dict:
    risk, is_fraud, amount = np.asarray(risk), np.asarray(is_fraud).astype(bool), np.asarray(amount, float)
    alert = risk >= t
    tp, fp = alert & is_fraud, alert & ~is_fraud
    stopped = float(amount[tp].sum())
    missed = float(amount[~alert & is_fraud].sum())
    cost = alert.sum() * review_cost + fp.sum() * friction_cost
    return {
        "threshold": float(t),
        "alerts": int(alert.sum()),
        "true_alerts": int(tp.sum()),
        "false_alerts": int(fp.sum()),
        "missed": int((~alert & is_fraud).sum()),
        "stopped_amount": round(stopped, 2),
        "missed_amount": round(missed, 2),
        "review_cost": round(float(cost), 2),
        "net_saving": round(stopped - float(cost), 2),
        "recall": float(tp.sum() / max(1, is_fraud.sum())),
        "precision": float(tp.sum() / max(1, alert.sum())),
    }


def curve(risk, is_fraud, amount, review_cost=REVIEW_COST, friction_cost=FRICTION_COST, steps=None):
    steps = steps if steps is not None else np.round(np.arange(0.02, 1.0, 0.01), 2)
    return [outcome(risk, is_fraud, amount, t, review_cost, friction_cost) for t in steps]


def best_threshold(risk, is_fraud, amount, review_cost=REVIEW_COST, friction_cost=FRICTION_COST) -> float:
    c = curve(risk, is_fraud, amount, review_cost, friction_cost)
    return max(c, key=lambda o: o["net_saving"])["threshold"]
