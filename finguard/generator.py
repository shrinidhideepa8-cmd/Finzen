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
4. Genuine customers sometimes look exactly like fraud: travellers on a new
   network in a new city, payday rent transfers, a new phone, late-night
   gaming top-ups, and student hostels where brand-new accounts share one
   Wi-Fi and one canteen. These are the false alarms a real bank deals with.
5. A bank learns about fraud late. Each fraud payment gets a `reported_at`
   time days or weeks later, some fraud is never reported, and a few genuine
   payments are wrongly disputed as fraud. Training may only use reports that
   had arrived by then; scoring always uses the true label.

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
    "lookalike",
]

REPORT_RATE = 0.92          # share of fraud that the victim eventually reports
REPORT_MEDIAN_DAYS = 6.0    # typical delay between a fraud payment and its report
FALSE_DISPUTE_RATE = 0.001  # genuine payments wrongly disputed as fraud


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

    def _add(self, ts, acc, device, ip, merchant_idx, amount, channel, tx_type, city, scenario="none", ring=None, lookalike="none"):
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
            "lookalike": lookalike,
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

    # ------------------------------------------------------------ look-alikes
    def _random_customer(self):
        return self.accounts[int(self.rng.integers(0, self.cfg.n_accounts))]

    def traveller(self, week):
        """Genuine: on holiday, new network, new city (sometimes abroad), bigger spends."""
        r = self.rng
        acc = self._random_customer()
        t = self._rand_time_in_week(week)
        ip, city = _ip(r), str(r.choice(CITIES + FOREIGN))
        for _ in range(int(r.integers(2, 6))):
            t += dt.timedelta(hours=float(r.uniform(0.3, 20)))
            self._add(t, acc, acc["devices"][0], ip, self._popular(), acc["level"] * r.uniform(1.5, 6),
                      str(r.choice(["card", "upi"])), "purchase", city, lookalike="traveller")

    def payday(self, week):
        """Genuine: rent or family transfer at the start of the month, far above usual."""
        r = self.rng
        acc = self._random_customer()
        day = self._week_start(week) + dt.timedelta(days=int(r.integers(0, 3)))
        t = _daytime(r, day)
        for _ in range(int(r.integers(1, 3))):
            t += dt.timedelta(minutes=int(r.integers(1, 30)))
            self._add(t, acc, acc["devices"][0], acc["ips"][0], self._popular(), acc["level"] * r.uniform(5, 14),
                      str(r.choice(["upi", "netbanking"])), "transfer", acc["city"], lookalike="payday")

    def new_phone(self, week):
        """Genuine: a customer upgrades their phone and carries on as normal."""
        r = self.rng
        acc = self._random_customer()
        dev = self.dev_ids.take()
        acc["devices"].insert(0, dev)
        t = self._rand_time_in_week(week)
        for _ in range(int(r.integers(2, 5))):
            t += dt.timedelta(hours=float(r.uniform(0.2, 30)))
            self._add(t, acc, dev, acc["ips"][0], int(r.choice(acc["favs"])), r.lognormal(np.log(acc["level"]), 0.8),
                      "upi", "purchase", acc["city"], lookalike="new_phone")

    def night_gamer(self, week):
        """Genuine: a burst of small top-ups late at night, like card testing."""
        r = self.rng
        acc = self._random_customer()
        t = self._rand_time_in_week(week, night=True)
        m = int(r.choice(acc["favs"]))
        for _ in range(int(r.integers(4, 10))):
            t += dt.timedelta(seconds=int(r.integers(30, 600)))
            self._add(t, acc, acc["devices"][0], acc["ips"][0], m, r.uniform(10, 200),
                      str(r.choice(["card", "upi"])), "purchase", acc["city"], lookalike="night_gamer")

    def hostel(self, week):
        """Genuine but ring-shaped: new student accounts opened together share the
        hostel Wi-Fi and pay the same small canteen over many days."""
        r = self.rng
        t0 = self._week_start(week) + dt.timedelta(days=int(r.integers(0, 4)))
        students = [self._new_customer(opened=t0 - dt.timedelta(days=int(r.integers(3, 25)))) for _ in range(int(r.integers(5, 11)))]
        self.accounts.extend(students)
        wifi = _ip(r)
        mid = self.mer_ids.take()
        self.merchants.append((mid, "dining"))
        canteen = len(self.merchants) - 1
        for s in students:
            s["level"] = float(r.choice([150, 300, 600]))
            for _ in range(int(r.integers(4, 9))):
                t = _daytime(r, t0 + dt.timedelta(days=int(r.integers(0, 12))))
                shared = r.random() < 0.7
                self._add(t, s, s["devices"][0], wifi if shared else s["ips"][0],
                          canteen if r.random() < 0.6 else self._popular(), s["level"] * r.uniform(0.3, 2),
                          "upi", "purchase", s["city"], lookalike="hostel")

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
            for _ in range(int(r.integers(6, 12))):
                self.traveller(week)
            for _ in range(int(r.integers(8, 14))):
                self.payday(week)
            for _ in range(int(r.integers(8, 14))):
                self.new_phone(week)
            for _ in range(int(r.integers(4, 9))):
                self.night_gamer(week)
            if r.random() < 0.5:
                self.hostel(week)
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
        df["reported_at"] = self._reports(df)
        return df

    def _reports(self, df: pd.DataFrame) -> pd.Series:
        """When (if ever) the bank hears that a payment was fraud."""
        r = np.random.default_rng(self.cfg.seed + 1)
        n = len(df)
        delay_days = np.clip(r.lognormal(np.log(REPORT_MEDIAN_DAYS), 0.8, n), 0.5, 60)
        fraud = df.is_fraud.to_numpy() == 1
        reported = fraud & (r.random(n) < REPORT_RATE)
        # a few genuine, larger payments get disputed anyway ("I didn't buy that")
        big = df.amount.to_numpy() > np.quantile(df.amount, 0.6)
        disputed = ~fraud & big & (r.random(n) < FALSE_DISPUTE_RATE / 0.4)
        when = df.timestamp + pd.to_timedelta(delay_days, unit="D")
        return when.where(reported | disputed)


def generate(cfg: Config = Config()) -> pd.DataFrame:
    return Generator(cfg).generate()


def known_labels(df: pd.DataFrame, at) -> pd.Series:
    """The labels a bank would have at time `at`: 1 only if a report had arrived."""
    return (df.reported_at.notna() & (df.reported_at < pd.Timestamp(at))).astype(int)
