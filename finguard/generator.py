"""Synthetic transaction generator (Indian rupee, 12 weeks).

Design rules that keep the benchmark honest:

1. Every identifier is drawn from the same pool and format, whether the account,
   device, IP or merchant is involved in fraud or not. (The first version gave
   fraud-ring accounts IDs like "AR00..." and suspicious merchants "MSUS...",
   so a model could read the answer from the ID.)
2. Legitimate customers also share things: families share a phone, offices and
   cafés share an IP. Sharing alone is not proof of fraud.
3. Fraud tactics change over time. Two tactics appear only in weeks 9-12, so a
   model trained on earlier weeks meets them for the first time in testing,
   just as a real system would.

No real people, cards or bank data are used.
"""
from __future__ import annotations

import datetime as dt
from dataclasses import dataclass

import numpy as np
import pandas as pd

START = dt.datetime(2026, 6, 1)
WEEKS = 12
NEW_TACTICS_FROM_WEEK = 9  # 1-based: weeks 9-12 contain tactics never seen before

CITIES = ["Mumbai", "Delhi", "Bengaluru", "Chennai", "Hyderabad", "Pune", "Kolkata", "Ahmedabad", "Jaipur", "Kochi"]
FOREIGN = ["Dubai", "Singapore", "London", "Lagos", "Bangkok"]
CATEGORIES = ["grocery", "fuel", "dining", "electronics", "fashion", "travel", "utilities", "pharmacy", "education", "entertainment", "wallet_topup", "gaming"]
CHANNELS = ["upi", "card", "netbanking", "atm"]

COLUMNS = [
    "transaction_id", "timestamp", "account_id", "device_id", "ip_address", "merchant_id",
    "merchant_category", "amount", "channel", "transaction_type", "city", "is_fraud", "scenario", "ring_id",
]


@dataclass
class Config:
    n_accounts: int = 2400
    n_merchants: int = 320
    tx_per_account_per_week: float = 1.6
    seed: int = 42


class IdPool:
    """Hands out unique IDs in one uniform format, in random order."""

    def __init__(self, prefix: str, rng: np.random.Generator, width: int = 6):
        self.prefix, self.rng, self.width, self.used = prefix, rng, width, set()

    def take(self) -> str:
        while True:
            v = f"{self.prefix}{int(self.rng.integers(10 ** (self.width - 1), 10 ** self.width))}"
            if v not in self.used:
                self.used.add(v)
                return v


def _ip(rng) -> str:
    first = int(rng.choice([49, 59, 103, 106, 117, 122, 152, 157, 182, 223]))
    return f"{first}.{rng.integers(0, 256)}.{rng.integers(0, 256)}.{rng.integers(1, 255)}"


def _daytime(rng, day: dt.datetime) -> dt.datetime:
    # legitimate activity peaks in the day and evening
    hour = int(rng.choice(24, p=_HOUR_P))
    return day + dt.timedelta(hours=hour, minutes=int(rng.integers(0, 60)), seconds=int(rng.integers(0, 60)))


_h = np.array([1, 0.5, 0.3, 0.3, 0.4, 0.8, 2, 4, 6, 7, 8, 8, 9, 8, 7, 7, 8, 9, 10, 10, 9, 7, 4, 2], dtype=float)
_HOUR_P = _h / _h.sum()


class Generator:
    def __init__(self, cfg: Config = Config()):
        self.cfg = cfg
        self.rng = np.random.default_rng(cfg.seed)
        r = self.rng
        self.acc_ids = IdPool("AC", r)
        self.dev_ids = IdPool("DV", r, 7)
        self.tx_counter = 0
        self.rows: list[dict] = []
        self.ring_counter = 0

        # merchants: legit ones exist from the start
        mer_ids = IdPool("MR", r, 5)
        self.merchants = [(mer_ids.take(), str(r.choice(CATEGORIES))) for _ in range(cfg.n_merchants)]
        self.mer_ids = mer_ids
        popularity = r.pareto(1.2, cfg.n_merchants) + 1
        self.merchant_p = popularity / popularity.sum()

        # shared public IPs (offices, cafés, campus wifi) used by many honest customers
        self.public_ips = [_ip(r) for _ in range(40)]

        self.accounts = []
        for _ in range(cfg.n_accounts):
            self.accounts.append(self._new_customer())
        # families: some customers share a phone with another customer
        for a in r.choice(len(self.accounts), size=int(0.06 * cfg.n_accounts), replace=False):
            b = int(r.integers(0, len(self.accounts)))
            self.accounts[a]["devices"].append(self.accounts[b]["devices"][0])

    def _popular(self) -> int:
        # only the original, established merchants have a popularity weight
        return int(self.rng.choice(len(self.merchant_p), p=self.merchant_p))

    def _new_customer(self, opened: dt.datetime | None = None) -> dict:
        r = self.rng
        level = float(r.choice([300, 800, 2000, 5000, 15000], p=[0.3, 0.32, 0.22, 0.12, 0.04]))
        return {
            "id": self.acc_ids.take(),
            "devices": [self.dev_ids.take() for _ in range(1 if r.random() < 0.75 else 2)],
            "ips": [_ip(r)] + ([str(r.choice(self.public_ips))] if r.random() < 0.35 else []),
            "city": str(r.choice(CITIES)),
            "level": level,
            "favs": list(r.choice(len(self.merchant_p), size=int(r.integers(3, 9)), replace=False, p=self.merchant_p)),
            "opened": opened or START - dt.timedelta(days=int(r.integers(30, 900))),
        }

    def _add(self, ts, acc, device, ip, merchant_idx, amount, channel, tx_type, city, scenario="none", ring=None):
        self.tx_counter += 1
        mid, cat = self.merchants[merchant_idx]
        self.rows.append({
            "transaction_id": f"TX{self.tx_counter:07d}",
            "timestamp": ts,
            "account_id": acc["id"],
            "device_id": device,
            "ip_address": ip,
            "merchant_id": mid,
            "merchant_category": cat,
            "amount": round(max(1.0, float(amount)), 2),
            "channel": channel,
            "transaction_type": tx_type,
            "city": city,
            "is_fraud": int(scenario != "none"),
            "scenario": scenario,
            "ring_id": ring,
        })

    # ------------------------------------------------------------------ legit
    def _legit_tx(self, acc, ts):
        r = self.rng
        m = int(r.choice(acc["favs"])) if r.random() < 0.7 else self._popular()
        amount = r.lognormal(np.log(acc["level"]), 0.7)
        self._add(
            ts, acc,
            str(r.choice(acc["devices"])),
            acc["ips"][0] if (len(acc["ips"]) == 1 or r.random() < 0.7) else acc["ips"][1],
            m, amount,
            str(r.choice(CHANNELS, p=[0.55, 0.3, 0.1, 0.05])),
            str(r.choice(["purchase", "transfer", "bill_payment"], p=[0.7, 0.18, 0.12])),
            acc["city"] if r.random() < 0.93 else str(r.choice(CITIES)),
        )

    def _legit(self):
        r = self.rng
        for acc in self.accounts:
            n = r.poisson(self.cfg.tx_per_account_per_week * WEEKS * r.uniform(0.4, 1.8))
            for _ in range(n):
                day = START + dt.timedelta(days=int(r.integers(0, WEEKS * 7)))
                self._legit_tx(acc, _daytime(r, day))

    # ------------------------------------------------------------------ fraud
    def _week_start(self, week: int) -> dt.datetime:
        return START + dt.timedelta(weeks=week - 1)

    def _rand_time_in_week(self, week: int, night: bool = False) -> dt.datetime:
        r = self.rng
        day = self._week_start(week) + dt.timedelta(days=int(r.integers(0, 7)))
        hour = int(r.integers(0, 5)) if night else int(r.integers(8, 23))
        return day + dt.timedelta(hours=hour, minutes=int(r.integers(0, 60)))

    def account_takeover(self, week):
        """Stolen login: new phone, new network, often a new city, big transfers fast."""
        r = self.rng
        acc = self.accounts[int(r.integers(0, len(self.accounts)))]
        t = self._rand_time_in_week(week, night=r.random() < 0.4)
        dev, ip = self.dev_ids.take(), _ip(r)
        city = str(r.choice(CITIES + FOREIGN))
        for _ in range(int(r.integers(2, 6))):
            t += dt.timedelta(minutes=int(r.integers(2, 40)))
            amt = acc["level"] * r.uniform(4, 15)
            self._add(t, acc, dev, ip, self._popular(), amt, "netbanking", "transfer", city, "account_takeover")

    def card_testing(self, week):
        """Stolen card details: many tiny test payments, then a large one."""
        r = self.rng
        acc = self.accounts[int(r.integers(0, len(self.accounts)))]
        t = self._rand_time_in_week(week, night=r.random() < 0.5)
        dev, ip = self.dev_ids.take(), _ip(r)
        for _ in range(int(r.integers(6, 15))):
            t += dt.timedelta(seconds=int(r.integers(20, 240)))
            self._add(t, acc, dev, ip, int(r.integers(0, len(self.merchant_p))), r.uniform(1, 60), "card", "purchase", acc["city"], "card_testing")
        for _ in range(int(r.integers(1, 3))):
            t += dt.timedelta(minutes=int(r.integers(3, 30)))
            self._add(t, acc, dev, ip, int(r.integers(0, len(self.merchant_p))), acc["level"] * r.uniform(3, 10), "card", "purchase", acc["city"], "card_testing")

    def _mule_accounts(self, n, opened):
        mules = [self._new_customer(opened=opened) for _ in range(n)]
        self.accounts.extend(mules)
        return mules

    def burst_ring(self, week):
        """Classic mule ring: new accounts share a few phones and networks and
        move money through the same merchants within hours."""
        r = self.rng
        self.ring_counter += 1
        ring = f"R{self.ring_counter:02d}"
        t0 = self._rand_time_in_week(week)
        mules = self._mule_accounts(int(r.integers(5, 11)), opened=t0 - dt.timedelta(days=int(r.integers(2, 20))))
        devices = [self.dev_ids.take() for _ in range(max(2, len(mules) // 3))]
        ips = [_ip(r) for _ in range(max(2, len(mules) // 3))]
        merchants = list(r.choice(len(self.merchant_p), size=3, replace=False))
        for m in mules:  # a little normal-looking warm-up activity first
            for _ in range(int(r.integers(1, 3))):
                self._legit_tx(m, t0 - dt.timedelta(days=int(r.integers(1, 10)), hours=int(r.integers(0, 12))))
            for _ in range(int(r.integers(3, 8))):
                t = t0 + dt.timedelta(minutes=int(r.integers(0, 300)))
                self._add(t, m, str(r.choice(devices)), str(r.choice(ips)), int(r.choice(merchants)), r.uniform(2000, 18000), "upi", "transfer", m["city"], "burst_ring", ring)

    def slow_ring(self, week):
        """NEW TACTIC (weeks 9-12 only): a ring that avoids bursts. Members use
        their own phones, amounts look normal, activity is spread over 10 days.
        What gives it away is structure: one shared network and a brand-new
        merchant that only ring members pay."""
        r = self.rng
        self.ring_counter += 1
        ring = f"R{self.ring_counter:02d}"
        t0 = self._week_start(week) + dt.timedelta(days=int(r.integers(0, 4)))
        mules = self._mule_accounts(int(r.integers(6, 12)), opened=t0 - dt.timedelta(days=int(r.integers(10, 40))))
        shared_ip = _ip(r)
        mid = self.mer_ids.take()
        self.merchants.append((mid, str(r.choice(["electronics", "wallet_topup", "gaming"]))))
        shell = len(self.merchants) - 1
        for m in mules:
            for _ in range(int(r.integers(2, 4))):
                self._legit_tx(m, t0 - dt.timedelta(days=int(r.integers(1, 9)), hours=int(r.integers(0, 12))))
            for _ in range(int(r.integers(3, 6))):
                t = t0 + dt.timedelta(days=float(r.uniform(0, 10)))
                ip = shared_ip if r.random() < 0.6 else m["ips"][0]
                self._add(t, m, m["devices"][0], ip, shell, m["level"] * r.uniform(1.0, 3.0), "upi", "purchase", m["city"], "slow_ring", ring)

    def sim_swap(self, week):
        """NEW TACTIC (weeks 9-12 only): the fraudster hijacks the victim's phone
        number, so the device looks familiar; the network is new and large
        transfers happen at night."""
        r = self.rng
        acc = self.accounts[int(r.integers(0, len(self.accounts)))]
        t = self._rand_time_in_week(week, night=True)
        ip = _ip(r)
        for _ in range(int(r.integers(2, 5))):
            t += dt.timedelta(minutes=int(r.integers(5, 50)))
            self._add(t, acc, acc["devices"][0], ip, self._popular(), acc["level"] * r.uniform(2.5, 8), "upi", "transfer", acc["city"], "sim_swap")

    def generate(self) -> pd.DataFrame:
        r = self.rng
        self._legit()
        for week in range(1, WEEKS + 1):
            for _ in range(int(r.integers(4, 8))):
                self.account_takeover(week)
            for _ in range(int(r.integers(3, 6))):
                self.card_testing(week)
            if r.random() < 0.75:
                self.burst_ring(week)
            if week >= NEW_TACTICS_FROM_WEEK:
                self.slow_ring(week)
                for _ in range(int(r.integers(5, 9))):
                    self.sim_swap(week)
        df = pd.DataFrame(self.rows, columns=COLUMNS)
        df["timestamp"] = pd.to_datetime(df["timestamp"])
        end = START + dt.timedelta(weeks=WEEKS)
        df = df[(df.timestamp >= START) & (df.timestamp < end)]
        df = df.sort_values(["timestamp", "transaction_id"]).reset_index(drop=True)
        # number transactions by time, so an ID never hints at how a row was generated
        df["transaction_id"] = [f"TX{i:07d}" for i in range(1, len(df) + 1)]
        df["week"] = ((df.timestamp - pd.Timestamp(START)).dt.days // 7 + 1).astype(int)
        return df


def generate(cfg: Config = Config()) -> pd.DataFrame:
    return Generator(cfg).generate()


def account_opened_dates(cfg: Config = Config()) -> dict:
    g = Generator(cfg)
    g.generate()
    return {a["id"]: a["opened"] for a in g.accounts}
