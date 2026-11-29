"""Online, point-in-time features.

`FeatureState` walks through transactions in time order and, for each one,
computes features from what happened BEFORE it, then records it. The same
class is used to build the training set and to score the live stream, so the
two can never disagree ("training/serving skew").

What is deliberately NOT a feature:
  - any fraud label of earlier transactions (in reality confirmed fraud is
    known days or weeks later, so using it leaks the future);
  - counts over the whole dataset (they include future transactions).
"""
from __future__ import annotations

import math
from collections import defaultdict, deque
from dataclasses import dataclass, field

HOUR = 3600.0
DAY = 86400.0

FEATURES = [
    "amount_log",
    "amount_vs_usual",        # amount / account's running mean
    "amount_z",               # standard score against the account's history
    "hour",
    "is_night",               # 00:00-04:59
    "account_age_days",       # since the account's first transaction we saw
    "account_tx_count",
    "secs_since_last",
    "tx_last_1h",
    "tx_last_24h",
    "amount_last_1h",
    "new_device",             # first time this account uses this device
    "new_ip",
    "new_city",
    "new_merchant",
    "device_accounts_7d",     # distinct accounts on this device in the last 7 days
    "ip_accounts_7d",
    "merchant_accounts_7d",   # distinct accounts paying this merchant in the last 7 days
    "merchant_age_days",      # how long we have seen this merchant
    "is_transfer",
    "channel_netbanking",
    "channel_card",
]


@dataclass
class AccountState:
    n: int = 0
    mean: float = 0.0
    m2: float = 0.0  # Welford running variance
    first_ts: float | None = None
    last_ts: float | None = None
    devices: set = field(default_factory=set)
    ips: set = field(default_factory=set)
    cities: set = field(default_factory=set)
    merchants: set = field(default_factory=set)
    recent: deque = field(default_factory=deque)  # (ts, amount) within 24h


class WindowedDistinct:
    """Distinct accounts seen per key within a sliding time window."""

    def __init__(self, window: float):
        self.window = window
        self.events: dict[str, deque] = defaultdict(deque)
        self.counts: dict[str, dict] = defaultdict(dict)

    def _expire(self, key, now):
        ev, cnt = self.events[key], self.counts[key]
        while ev and ev[0][0] < now - self.window:
            _, acc = ev.popleft()
            cnt[acc] -= 1
            if cnt[acc] == 0:
                del cnt[acc]

    def count(self, key, now, include: str | None = None) -> int:
        self._expire(key, now)
        c = self.counts[key]
        return len(c) + (1 if include is not None and include not in c else 0)

    def add(self, key, now, acc):
        self.events[key].append((now, acc))
        self.counts[key][acc] = self.counts[key].get(acc, 0) + 1


class FeatureState:
    def __init__(self):
        self.accounts: dict[str, AccountState] = defaultdict(AccountState)
        self.device_win = WindowedDistinct(7 * DAY)
        self.ip_win = WindowedDistinct(7 * DAY)
        self.merchant_win = WindowedDistinct(7 * DAY)
        self.merchant_first: dict[str, float] = {}

    def features(self, tx: dict) -> dict:
        """Features for `tx` from history only. Does not change the state."""
        ts = tx["ts"]
        a = self.accounts.get(tx["account_id"]) or AccountState()
        amount = float(tx["amount"])
        std = math.sqrt(a.m2 / (a.n - 1)) if a.n > 1 else 0.0
        recent = [(t, x) for t, x in a.recent if t >= ts - DAY]
        last_hour = [x for t, x in recent if t >= ts - HOUR]
        hour = (ts % DAY) / HOUR  # timestamps are local-time epoch seconds
        first_m = self.merchant_first.get(tx["merchant_id"])
        return {
            "amount_log": math.log1p(amount),
            "amount_vs_usual": amount / (a.mean + 1.0) if a.n else 1.0,
            "amount_z": (amount - a.mean) / (std + 1.0) if a.n > 1 else 0.0,
            "hour": hour,
            "is_night": float(hour < 5),
            "account_age_days": (ts - a.first_ts) / DAY if a.first_ts is not None else 0.0,
            "account_tx_count": float(a.n),
            "secs_since_last": min(ts - a.last_ts, 30 * DAY) if a.last_ts is not None else 30 * DAY,
            "tx_last_1h": float(len(last_hour)),
            "tx_last_24h": float(len(recent)),
            "amount_last_1h": float(sum(last_hour)),
            "new_device": float(tx["device_id"] not in a.devices),
            "new_ip": float(tx["ip_address"] not in a.ips),
            "new_city": float(tx["city"] not in a.cities) if a.n else 0.0,
            "new_merchant": float(tx["merchant_id"] not in a.merchants),
            "device_accounts_7d": float(self.device_win.count(tx["device_id"], ts, include=tx["account_id"])),
            "ip_accounts_7d": float(self.ip_win.count(tx["ip_address"], ts, include=tx["account_id"])),
            "merchant_accounts_7d": float(self.merchant_win.count(tx["merchant_id"], ts, include=tx["account_id"])),
            "merchant_age_days": (ts - first_m) / DAY if first_m is not None else 0.0,
            "is_transfer": float(tx["transaction_type"] == "transfer"),
            "channel_netbanking": float(tx["channel"] == "netbanking"),
            "channel_card": float(tx["channel"] == "card"),
        }

    def update(self, tx: dict) -> None:
        """Record `tx` so later transactions can see it."""
        ts, acc_id = tx["ts"], tx["account_id"]
        a = self.accounts[acc_id]
        amount = float(tx["amount"])
        a.n += 1
        d = amount - a.mean
        a.mean += d / a.n
        a.m2 += d * (amount - a.mean)
        if a.first_ts is None:
            a.first_ts = ts
        a.last_ts = ts
        a.devices.add(tx["device_id"])
        a.ips.add(tx["ip_address"])
        a.cities.add(tx["city"])
        a.merchants.add(tx["merchant_id"])
        a.recent.append((ts, amount))
        while a.recent and a.recent[0][0] < ts - DAY:
            a.recent.popleft()
        self.device_win.add(tx["device_id"], ts, acc_id)
        self.ip_win.add(tx["ip_address"], ts, acc_id)
        self.merchant_win.add(tx["merchant_id"], ts, acc_id)
        self.merchant_first.setdefault(tx["merchant_id"], ts)

    def process(self, tx: dict) -> dict:
        f = self.features(tx)
        self.update(tx)
        return f


def to_record(row) -> dict:
    """Turn a DataFrame row (or dict) into the plain dict the state expects."""
    get = row.get if isinstance(row, dict) else row.__getitem__
    ts = get("timestamp")
    # timestamps are naive local time (IST); reading them as UTC epochs keeps
    # "seconds since midnight" equal to the local clock, which the hour feature uses
    epoch = ts.timestamp() if hasattr(ts, "timestamp") else float(ts)
    return {
        "ts": epoch,
        "account_id": get("account_id"),
        "device_id": get("device_id"),
        "ip_address": get("ip_address"),
        "merchant_id": get("merchant_id"),
        "city": get("city"),
        "amount": get("amount"),
        "channel": get("channel"),
        "transaction_type": get("transaction_type"),
    }


def build_feature_table(df):
    """Run the whole (time-sorted) DataFrame through a fresh FeatureState."""
    import pandas as pd

    state = FeatureState()
    rows = [state.process(to_record(r)) for r in df.to_dict("records")]
    return pd.DataFrame(rows, columns=FEATURES, index=df.index), state
