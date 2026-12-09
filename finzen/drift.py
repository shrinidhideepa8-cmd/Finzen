"""Drift alarm: notice when fraud starts getting past the model.

Every fraud report the bank receives is checked against what the model did
with that payment at the time. A report for a payment the model let through
is a "missed case". On normal weeks missed cases arrive at a steady rate;
when fraudsters switch to a tactic the model has never seen, the rate jumps.

  - count missed cases (distinct accounts) reported over the last 7 days
  - compare with the 7-day rate seen during a calm, held-out stretch
  - alarm when the count would happen by chance less than 1 time in 1,000
    (one-sided Poisson test)

When the alarm is on, the payments behind those reports are compared with the
fraud the model was trained on (population stability index), which points at
what changed, for example "night-time" and "new network".

This uses the same late, imperfect reports the model learns from, so it
reacts days after a new tactic starts, not instantly. That delay is measured
and shown rather than hidden.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.stats import poisson

from .features import FEATURES

P_ALARM = 1e-3
WINDOW_DAYS = 7


def missed_cases(df: pd.DataFrame, risk: pd.Series, threshold: float) -> pd.DataFrame:
    """One row per (account, report day) for reported payments that were not held."""
    rows = df.loc[risk.index]
    miss = rows[rows.reported_at.notna() & (risk < threshold).to_numpy()]
    out = pd.DataFrame({"account_id": miss.account_id, "day": miss.reported_at.dt.normalize()}, index=miss.index)
    return out.drop_duplicates(["account_id", "day"])


@dataclass
class DriftMonitor:
    per_day: float      # calm-period missed cases per day
    bins: dict
    ref_hist: dict

    def status(self, count_7d: int) -> dict:
        lam = self.per_day * WINDOW_DAYS
        p = float(poisson.sf(count_7d - 1, lam)) if count_7d else 1.0
        return {"missed_7d": int(count_7d), "expected_7d": round(lam, 1), "p_value": p, "alarm": bool(p < P_ALARM)}

    def psi(self, X: pd.DataFrame, top: int = 3) -> list:
        out = []
        for f in FEATURES:
            h, _ = np.histogram(X[f].clip(self.bins[f][0], self.bins[f][-1]), self.bins[f])
            q = (h + 0.5) / (h.sum() + 0.5 * len(h))
            p = self.ref_hist[f]
            out.append((f, float(np.sum((q - p) * np.log(q / p)))))
        return [{"feature": f, "psi": round(v, 3)} for f, v in sorted(out, key=lambda kv: -kv[1])[:top]]


def fit(X_fraud: pd.DataFrame, calm_cases: pd.DataFrame, calm_days: int) -> DriftMonitor:
    """X_fraud: features of fraud the model was trained on (the reference).
    calm_cases: missed cases reported during a held-out calm stretch."""
    bins, ref = {}, {}
    for f in FEATURES:
        edges = np.unique(np.quantile(X_fraud[f], np.linspace(0, 1, 11)))
        if len(edges) < 3:
            lo, hi = float(X_fraud[f].min()), float(X_fraud[f].max())
            edges = np.array([lo - 0.5, lo + 0.5, max(hi, lo + 0.5) + 1])
        h, _ = np.histogram(X_fraud[f].clip(edges[0], edges[-1]), edges)
        bins[f], ref[f] = edges, (h + 0.5) / (h.sum() + 0.5 * len(h))
    return DriftMonitor(max(len(calm_cases) / calm_days, 0.5), bins, ref)


def daily(monitor: DriftMonitor, cases: pd.DataFrame, X: pd.DataFrame, days) -> list:
    """Alarm status at the end of each day in `days`."""
    out = []
    for d in pd.DatetimeIndex(days):
        recent = cases[(cases.day > d - pd.Timedelta(days=WINDOW_DAYS)) & (cases.day <= d)]
        st = monitor.status(len(recent))
        st["day"] = str(d.date())
        st["missed_today"] = int((cases.day == d).sum())
        if st["alarm"]:
            st["moved"] = monitor.psi(X.loc[recent.index])
        out.append(st)
    return out
