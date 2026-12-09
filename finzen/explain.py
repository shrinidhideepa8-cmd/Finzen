"""Plain-language reasons for an alert.

For each feature we know how normal transactions behave (from training). A
reason is shown when this transaction is unusual on a feature the model
relies on: beyond the 99th percentile of normal behaviour for numbers, or a
"first time" flag that is rare for normal customers.
"""
from __future__ import annotations

import pandas as pd

TEMPLATES = {
    "amount_vs_usual": lambda f: f"Amount is {f['amount_vs_usual']:.1f}× this account's usual spend",
    "amount_z": lambda f: "Amount far outside this account's normal range",
    "tx_last_1h": lambda f: f"{int(f['tx_last_1h'])} other payments from this account in the last hour",
    "tx_last_24h": lambda f: f"{int(f['tx_last_24h'])} payments from this account in 24 hours",
    "amount_last_1h": lambda f: f"₹{f['amount_last_1h']:,.0f} already spent in the last hour",
    "is_night": lambda f: "Made between midnight and 5 am",
    "new_device": lambda f: "First payment from this phone or computer",
    "new_ip": lambda f: "First payment from this network",
    "new_city": lambda f: "First payment from this city",
    "device_accounts_7d": lambda f: f"This device was used by {int(f['device_accounts_7d'])} accounts this week",
    "ip_accounts_7d": lambda f: f"This network was used by {int(f['ip_accounts_7d'])} accounts this week",
    "merchant_age_days": lambda f: f"Merchant first seen {f['merchant_age_days']:.0f} days ago",
    "account_age_days": lambda f: f"Account active for only {f['account_age_days']:.0f} days",
    "secs_since_last": lambda f: "Seconds after the previous payment",
}

# direction: +1 unusual when high, -1 unusual when low
DIRECTION = {"merchant_age_days": -1, "account_age_days": -1, "secs_since_last": -1}
FLAGS = ("new_device", "new_ip", "new_city", "is_night")
RARE_FLAG = 0.10  # a yes/no signal is unusual if fewer than 10% of normal payments have it


def fit_reference(X_normal: pd.DataFrame) -> dict:
    """Numbers: the 99th (or 1st) percentile of normal payments.
    Yes/no flags: how often normal payments have them."""
    ref = {}
    for f in TEMPLATES:
        if f in FLAGS:
            ref[f] = float(X_normal[f].mean())
        elif DIRECTION.get(f, 1) > 0:
            ref[f] = float(X_normal[f].quantile(0.99))
        else:
            ref[f] = float(X_normal[f].quantile(0.01))
    return ref


def reasons(features: dict, reference: dict, importance: dict, top: int = 3) -> list[str]:
    hits = []
    for f, cut in reference.items():
        v = features[f]
        unusual = v < cut if DIRECTION.get(f, 1) < 0 else v > cut
        if f in FLAGS:
            unusual = v >= 1 and cut < RARE_FLAG
        if f == "account_age_days" and features["account_tx_count"] < 3:
            unusual = False  # every customer is new once; only meaningful with some history
        if unusual:
            hits.append((importance.get(f, 0.0), f))
    hits.sort(reverse=True)
    return [TEMPLATES[f](features) for _, f in hits[:top]]
