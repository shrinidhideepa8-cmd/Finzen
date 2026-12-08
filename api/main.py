"""FinGuard API.

A background loop replays the four test weeks as a live feed: every transaction
goes through the SAME online feature code used in training (finguard.features)
and the model that was live that week, one at a time, in time order. The model
is swapped at each week boundary for the one retrained on the reports that had
arrived by then. Ring flags appear only once the ring had been detected, and the
drift alarm shows its state at the end of the previous day. Every connected
dashboard receives the same events over Server-Sent Events.

Run locally:  uvicorn api.main:app --reload   (from the repo root)
"""
from __future__ import annotations

import asyncio
import json
import math
import os
import pickle
import time
from collections import defaultdict, deque
from contextlib import asynccontextmanager
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from finguard import costs
from finguard.explain import reasons
from finguard.features import FEATURES, to_record

ART = Path(__file__).resolve().parents[1] / "artifacts"
SPEED = float(os.environ.get("FEED_INTERVAL_SECONDS", "0.7"))  # seconds between transactions
RECENT = 40


def _origins() -> list[str]:
    raw = os.environ.get("CLIENT_ORIGIN", "http://localhost:5173")
    out = []
    for o in raw.split(","):
        o = o.strip()
        if not o:
            continue
        if not o.startswith("http"):
            o = f"https://{o}" if "." in o else f"https://{o}.onrender.com"
        out.append(o)
    return out


class LiveFeed:
    def __init__(self):
        bundle = joblib.load(ART / "model.joblib")
        self.models = {int(k): m for k, m in bundle["models"].items()}
        for m in self.models.values():
            m.forest.n_jobs = 1
        self.model = self.models[min(self.models)]
        self.reference = bundle["reference"]
        self.importance = bundle["importance"]
        self.checkpoint = (ART / "state_before_test.pkl").read_bytes()
        self.stream = pd.read_csv(ART / "test_stream.csv.gz", parse_dates=["timestamp"], keep_default_na=False)
        self.report = json.loads((ART / "metrics.json").read_text())
        self.rings = json.loads((ART / "rings.json").read_text())
        self.scores = json.loads((ART / "test_scores.json").read_text())
        self.ring_of = {acc: (r["id"], r["detected_at"]) for r in self.rings for acc in r["members"]}
        self.drift = {d["day"]: d for d in json.loads((ART / "drift_days.json").read_text())}
        self.recent: deque = deque(maxlen=RECENT)
        self.subscribers: set[asyncio.Queue] = set()
        self.reset()

    def reset(self):
        self.state = pickle.loads(self.checkpoint)
        self.pos = 0
        self.model = self.models[min(self.models)]
        self.now = None
        self.stats = {"processed": 0, "alerts": 0, "true_alerts": 0, "false_alerts": 0, "missed": 0, "unsure": 0,
                      "stopped_amount": 0.0, "missed_amount": 0.0, "review_cost": 0.0, "loop": getattr(self, "stats", {}).get("loop", 0) + 1}

    def score(self, row: dict) -> dict:
        self.model = self.models.get(int(row["week"]), self.model)
        self.now = pd.Timestamp(row["timestamp"])
        f = self.state.process(to_record(row))
        X = pd.DataFrame([f], columns=FEATURES)
        risk = float(self.model.risk(X)[0])
        alert = risk >= self.model.threshold
        band = str(self.model.band([risk])[0])
        ring = self.ring_of.get(row["account_id"])
        ring = ring[0] if ring and pd.Timestamp(ring[1]) <= self.now else None
        why = reasons(f, self.reference, self.importance) if risk >= 0.15 else []
        fraud = bool(row["is_fraud"])
        s = self.stats
        s["processed"] += 1
        s["unsure"] += band == "unsure"
        if alert:
            s["alerts"] += 1
            s["review_cost"] += costs.REVIEW_COST + (0 if fraud else costs.FRICTION_COST)
            if fraud:
                s["true_alerts"] += 1
                s["stopped_amount"] += float(row["amount"])
            else:
                s["false_alerts"] += 1
        elif fraud:
            s["missed"] += 1
            s["missed_amount"] += float(row["amount"])
        return {
            "id": row["transaction_id"],
            "time": str(row["timestamp"]),
            "account": row["account_id"],
            "amount": float(row["amount"]),
            "category": row["merchant_category"],
            "channel": row["channel"],
            "type": row["transaction_type"],
            "city": row["city"],
            "risk": round(risk, 3),
            "alert": alert,
            "band": band,
            "reasons": why,
            "ring": ring,
            # ground truth, as an investigation would later confirm it
            "fraud": fraud,
            "scenario": row["scenario"],
            "lookalike": row.get("lookalike", "none"),
        }

    def snapshot(self) -> dict:
        s = dict(self.stats)
        s["net_saving"] = round(s["stopped_amount"] - s["review_cost"], 2)
        s["threshold"] = self.model.threshold
        s["position"] = self.pos
        s["total"] = len(self.stream)
        s["model"] = {"trained_until": self.model.trained_until, "labels_used": self.model.labels_used,
                      "fraud_line": self.model.fraud_line, "genuine_line": self.model.genuine_line}
        s["drift"] = self.drift_status()
        return s

    def drift_status(self):
        """Alarm state at the end of the previous day (what a team would see this morning)."""
        if self.now is None:
            return None
        return self.drift.get(str((self.now.normalize() - pd.Timedelta(days=1)).date()))

    async def run(self):
        rows = self.stream.to_dict("records")
        while True:
            if self.pos >= len(rows):
                self.reset()
            ev = self.score(rows[self.pos])
            self.pos += 1
            self.recent.append(ev)
            msg = {"event": ev, "stats": self.snapshot()}
            for q in list(self.subscribers):
                if q.qsize() < 200:
                    q.put_nowait(msg)
            await asyncio.sleep(SPEED)


feed: LiveFeed | None = None


@asynccontextmanager
async def lifespan(_app: FastAPI):
    global feed
    feed = LiveFeed()
    task = asyncio.create_task(feed.run())
    yield
    task.cancel()


app = FastAPI(title="FinGuard AI", version="3.0.0", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=_origins(), allow_methods=["GET", "POST"], allow_headers=["*"])


@app.get("/api/health")
def health():
    return {"ok": True, "processed": feed.stats["processed"] if feed else 0}


@app.get("/api/feed")
async def live(request: Request):
    q: asyncio.Queue = asyncio.Queue()
    feed.subscribers.add(q)

    async def events():
        try:
            yield f"data: {json.dumps({'recent': list(feed.recent), 'stats': feed.snapshot()})}\n\n"
            while True:
                if await request.is_disconnected():
                    break
                try:
                    msg = await asyncio.wait_for(q.get(), timeout=15)
                    yield f"data: {json.dumps(msg)}\n\n"
                except asyncio.TimeoutError:
                    yield ": keep-alive\n\n"
        finally:
            feed.subscribers.discard(q)

    return StreamingResponse(events(), media_type="text/event-stream", headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@app.get("/api/stats")
def stats():
    return feed.snapshot()


@app.get("/api/report")
def report():
    return feed.report


@app.get("/api/scores")
def scores():
    return feed.scores


@app.get("/api/learning")
def learning():
    r = feed.report
    test_days = [d for d in feed.drift.values() if d["day"] >= str(min(feed.stream.timestamp).date())]
    return {k: r.get(k) for k in ("weekly", "label_maturity", "conformal", "drift", "static_split", "time_split", "across_seeds")} | {"drift_days": test_days}


@app.get("/api/rings")
def ring_list():
    return [{k: v for k, v in r.items() if k not in ("nodes", "edges")} for r in feed.rings]


@app.get("/api/rings/{ring_id}")
def ring(ring_id: str):
    for r in feed.rings:
        if r["id"] == ring_id:
            members = set(r["members"])
            tx = feed.stream[feed.stream.account_id.isin(members)].sort_values("timestamp")
            return {**r, "sample": tx.head(25).assign(timestamp=tx.timestamp.astype(str)).to_dict("records")}
    raise HTTPException(404, "Ring not found")


class WhatIf(BaseModel):
    amount: float = Field(gt=0, le=10_000_000)
    usual_amount: float = Field(gt=0, le=10_000_000, default=1500)
    hour: int = Field(ge=0, le=23, default=14)
    new_device: bool = False
    new_network: bool = False
    new_city: bool = False
    payments_last_hour: int = Field(ge=0, le=50, default=0)
    accounts_on_device: int = Field(ge=1, le=50, default=1)
    account_age_days: float = Field(ge=0, le=3650, default=180)
    transfer: bool = False
    channel: str = Field(default="upi", pattern="^(upi|card|netbanking|atm)$")


_hits: dict[str, deque] = defaultdict(deque)
RATE_LIMIT = int(os.environ.get("WHATIF_PER_MINUTE", "30"))


def _allow(ip: str) -> bool:
    now, q = time.monotonic(), _hits[ip]
    while q and now - q[0] > 60:
        q.popleft()
    if len(q) >= RATE_LIMIT:
        return False
    q.append(now)
    if len(_hits) > 5000:   # forget idle visitors
        for k in [k for k, v in _hits.items() if not v or now - v[-1] > 60]:
            _hits.pop(k, None)
    return True


@app.post("/api/whatif")
def what_if(w: WhatIf, request: Request):
    """Score a hand-built transaction, starting from a typical customer."""
    ip = request.headers.get("x-forwarded-for", request.client.host if request.client else "?").split(",")[0].strip()
    if not _allow(ip):
        raise HTTPException(429, "Too many tries. Wait a minute and try again.")
    f = {
        "amount_log": math.log1p(w.amount),
        "amount_vs_usual": w.amount / (w.usual_amount + 1),
        "amount_z": (w.amount - w.usual_amount) / (0.7 * w.usual_amount + 1),
        "hour": float(w.hour),
        "is_night": float(w.hour < 5),
        "account_age_days": w.account_age_days,
        "account_tx_count": max(1.0, w.account_age_days / 7 * 1.6),
        "secs_since_last": 600.0 if w.payments_last_hour else 3 * 86400.0,
        "tx_last_1h": float(w.payments_last_hour),
        "tx_last_24h": float(w.payments_last_hour + 1),
        "amount_last_1h": float(w.payments_last_hour * w.amount * 0.5),
        "new_device": float(w.new_device),
        "new_ip": float(w.new_network),
        "new_city": float(w.new_city),
        "new_merchant": 0.5,
        "device_accounts_7d": float(w.accounts_on_device),
        "ip_accounts_7d": 2.0,
        "merchant_accounts_7d": 60.0,
        "merchant_age_days": 40.0,
        "is_transfer": float(w.transfer),
        "channel_netbanking": float(w.channel == "netbanking"),
        "channel_card": float(w.channel == "card"),
    }
    X = pd.DataFrame([f], columns=FEATURES)
    risk = float(feed.model.risk(X)[0])
    return {"risk": round(risk, 3), "alert": risk >= feed.model.threshold, "threshold": feed.model.threshold,
            "band": str(feed.model.band([risk])[0]),
            "reasons": reasons(f, feed.reference, feed.importance, top=4)}
