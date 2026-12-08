"""Fraud-ring detection: look at groups of accounts, not single transactions.

1. Link two accounts when, inside the time window, they
   - used the same device,
   - used the same network (IP), unless it is a busy public network, or
   - paid the same *rare* merchant (few distinct customers).
   Busy public IPs and popular merchants link honest strangers, so they are
   ignored above a size limit.
2. Find tightly-knit groups with Louvain community detection.
3. Score each group: how many links its members share, how new the accounts
   are, and how risky the transaction model thinks their payments are.

A group is flagged as a ring when its score passes a threshold chosen on the
validation weeks.

`stream` runs this every few hours on a sliding window of past payments only,
the way it would run in production, so a ring is "caught" at the moment the
evidence existed, never with hindsight.
"""
from __future__ import annotations

from collections import defaultdict
from itertools import combinations

import networkx as nx
import numpy as np
import pandas as pd

MAX_IP_ACCOUNTS = 12        # bigger = public wifi / office network
MAX_DEVICE_ACCOUNTS = 12
RARE_MERCHANT_ACCOUNTS = 15  # merchants paid by at most this many accounts in the window
MIN_RING_SIZE = 4
MAX_GROUP = 20               # crews we look for are small; bigger groups are split again


def build_account_graph(df: pd.DataFrame) -> nx.Graph:
    G = nx.Graph()
    links: dict[tuple, dict] = defaultdict(lambda: {"device": 0, "ip": 0, "ip_w": 0.0, "merchant": 0})

    def link(groups: pd.Series, kind: str, limit: int):
        for key, accounts in groups.items():
            accs = sorted(set(accounts))
            if 2 <= len(accs) <= limit:
                for a, b in combinations(accs, 2):
                    links[(a, b)][kind] += 1
                    if kind == "ip":
                        links[(a, b)]["ip_w"] += 2.0 * min(1.0, 3.0 / (len(accs) - 1))

    link(df.groupby("device_id").account_id.unique(), "device", MAX_DEVICE_ACCOUNTS)
    link(df.groupby("ip_address").account_id.unique(), "ip", MAX_IP_ACCOUNTS)
    link(df.groupby("merchant_id").account_id.unique(), "merchant", RARE_MERCHANT_ACCOUNTS)

    for (a, b), k in links.items():
        # a shared merchant alone is weak evidence; shared hardware is strong.
        # Busier networks count for less: two people on one home router say
        # more than ten people on one hostel Wi-Fi.
        w = 3.0 * k["device"] + k["ip_w"] + 1.0 * k["merchant"]
        G.add_edge(a, b, weight=w, device=k["device"], ip=k["ip"], merchant=k["merchant"])
    return G


def detect_communities(G: nx.Graph, seed: int = 7) -> list[set]:
    """Louvain community detection, then split any group bigger than MAX_GROUP.

    On a busy two-week graph Louvain tends to absorb a small crew into a large
    neighbourhood of loosely linked strangers, which hides it. Re-running
    Louvain inside oversized groups at a higher resolution recovers the tight
    cores. (An earlier alternative, taking small connected clusters whole,
    caught fewer rings on validation weeks.)
    """
    if G.number_of_edges() == 0:
        return []

    def split(nodes, resolution, depth):
        if len(nodes) <= MAX_GROUP or depth >= 4:
            return [nodes]
        parts = nx.community.louvain_communities(G.subgraph(nodes), weight="weight", resolution=resolution, seed=seed)
        if len(parts) == 1:
            return split(nodes, resolution * 1.6, depth + 1)
        return [c for p in parts for c in split(p, resolution * 1.6, depth + 1)]

    top = nx.community.louvain_communities(G, weight="weight", resolution=1.0, seed=seed)
    comms = [c for t in top for c in split(t, 1.6, 0)]
    return [c for c in comms if MIN_RING_SIZE <= len(c) <= MAX_GROUP]


def score_rings(df: pd.DataFrame, G: nx.Graph, communities: list[set], tx_risk: pd.Series,
                acc_first: pd.Series | None = None, now=None) -> pd.DataFrame:
    """One row per candidate group with the signals behind its score."""
    rows = []
    acc_first = acc_first if acc_first is not None else df.groupby("account_id").timestamp.min()
    window_end = now if now is not None else df.timestamp.max()
    mer_accounts = df.groupby("merchant_id").account_id.nunique()
    rows_of = df.groupby("account_id").indices
    risk_vals = tx_risk.reindex(df.index).to_numpy()
    for i, members in enumerate(communities):
        sub = G.subgraph(members)
        n = len(members)
        density = nx.density(sub)
        shared_devices = sum(1 for _, _, d in sub.edges(data=True) if d["device"])
        shared_ips = sum(1 for _, _, d in sub.edges(data=True) if d["ip"])
        pos = np.concatenate([rows_of[a] for a in members if a in rows_of])
        txs = df.iloc[pos]
        risk = pd.Series(risk_vals[pos])
        young = float(((window_end - acc_first.loc[list(members)]).dt.days < 21).mean())
        # money funnelled into a merchant that (almost) only this group pays:
        # how mule rings cash out, and rare for genuine groups
        mer_members = txs.groupby("merchant_id").account_id.nunique()
        private = mer_members[(mer_members >= 3) & (mer_members >= 0.8 * mer_accounts.loc[mer_members.index])].index
        funnel = min(1.0, float(txs[txs.merchant_id.isin(private)].amount.sum()) / n / 10_000)
        # each signal is in [0, 1]; the weights are set by hand, not tuned
        score = (
            0.30 * density
            + 0.20 * min(1.0, (shared_devices + shared_ips) / (2 * n))
            + 0.10 * young
            + 0.20 * float(risk.quantile(0.75))
            + 0.20 * funnel
        )
        rows.append({
            "community": i,
            "members": sorted(members),
            "size": n,
            "density": round(density, 3),
            "shared_device_links": shared_devices,
            "shared_ip_links": shared_ips,
            "young_share": round(young, 2),
            "risk_p75": round(float(risk.quantile(0.75)), 3),
            "funnel": round(funnel, 3),
            "transactions": int(len(txs)),
            "amount": round(float(txs.amount.sum()), 2),
            "score": round(score, 3),
        })
    return pd.DataFrame(rows).sort_values("score", ascending=False).reset_index(drop=True) if rows else pd.DataFrame()


def match_rings(candidates: pd.DataFrame, df: pd.DataFrame, flagged_mask) -> dict:
    """Compare flagged groups with the rings we injected.

    A true ring counts as caught when one flagged group contains at least half
    of its accounts and at least half of that group belongs to the ring.
    """
    truth = df[df.ring_id.notna()].groupby("ring_id").account_id.apply(set).to_dict()
    flagged = candidates[flagged_mask]
    caught, used = {}, set()
    for rid, accs in truth.items():
        for idx, g in flagged.iterrows():
            m = set(g.members)
            overlap = len(accs & m)
            if overlap >= 0.5 * len(accs) and overlap >= 0.5 * len(m):
                caught[rid] = int(g.community)
                used.add(idx)
                break
    return {
        "true_rings": len(truth),
        "caught": len(caught),
        "flagged_groups": int(len(flagged)),
        "false_groups": int(len(flagged) - len(used)),
        "caught_ids": caught,
    }


def pick_ring_threshold(candidates: pd.DataFrame, df: pd.DataFrame) -> float:
    """Lowest-false-alarm threshold that still catches the most rings (validation)."""
    best = (-1, 1e9, 1.0)
    for t in np.round(np.arange(0.2, 0.95, 0.01), 2):
        r = match_rings(candidates, df, candidates.score >= t)
        key = (r["caught"], -r["false_groups"])
        if key > (best[0], -best[1]):
            best = (r["caught"], r["false_groups"], float(t))
    return best[2]


def ring_layout(G: nx.Graph, members) -> dict:
    """Node positions (0-1 box) and edges for drawing one ring in the dashboard."""
    sub = G.subgraph(members)
    pos = nx.spring_layout(sub, seed=3, weight="weight")
    xs = np.array([p[0] for p in pos.values()])
    ys = np.array([p[1] for p in pos.values()])
    def norm(v, lo, hi):
        return 0.5 if hi - lo < 1e-9 else (v - lo) / (hi - lo)
    nodes = [{"id": n, "x": round(norm(p[0], xs.min(), xs.max()), 3), "y": round(norm(p[1], ys.min(), ys.max()), 3)} for n, p in pos.items()]
    edges = [{"a": a, "b": b, "device": d["device"], "ip": d["ip"], "merchant": d["merchant"]} for a, b, d in sub.edges(data=True)]
    return {"nodes": nodes, "edges": edges}


# ---------------------------------------------------------------- streaming
def stream(df: pd.DataFrame, risk: pd.Series, start, end, every_hours: int = 6, window_days: int = 14,
           not_before=None) -> list:
    """Run detection every `every_hours` from start to end, each time on the
    payments of the previous `window_days` (and never before `not_before`)."""
    acc_first = df.groupby("account_id").timestamp.min()
    runs = []
    t = pd.Timestamp(start) + pd.Timedelta(hours=every_hours)
    lo_limit = pd.Timestamp(not_before) if not_before is not None else None
    while t <= pd.Timestamp(end):
        lo = t - pd.Timedelta(days=window_days)
        if lo_limit is not None:
            lo = max(lo, lo_limit)
        part = df[(df.timestamp >= lo) & (df.timestamp < t)]
        G = build_account_graph(part)
        cands = score_rings(part, G, detect_communities(G), risk, acc_first, t)
        runs.append({"at": t, "candidates": cands, "graph": G, "part_index": part.index})
        t += pd.Timedelta(hours=every_hours)
    return runs


def _same(a: set, b: set) -> bool:
    return len(a & b) >= 0.5 * min(len(a), len(b))


def evaluate_stream(runs: list, df: pd.DataFrame, threshold: float) -> dict:
    """Which true rings were caught, when, and how many distinct false groups."""
    truth = df[df.ring_id.notna()].groupby("ring_id").account_id.apply(set).to_dict()
    ring_start = df[df.ring_id.notna() & df.is_fraud.eq(1)].groupby("ring_id").timestamp.min()
    first_run = runs[0]["at"] if runs else None
    all_truth = dict(truth)
    # only rings whose fraud is still going on when detection starts can be judged;
    # a group matching an older ring is neither a catch nor a false alarm
    truth = {r: a for r, a in truth.items() if first_run is None or
             df[(df.ring_id == r) & df.is_fraud.eq(1)].timestamp.max() >= first_run - pd.Timedelta(hours=6)}
    caught, groups = {}, []   # groups: distinct flagged groups over time
    for run in runs:
        c = run["candidates"]
        if not len(c):
            continue
        for _, g in c[c.score >= threshold].iterrows():
            m = set(g.members)
            match = next((rid for rid, accs in all_truth.items()
                          if len(accs & m) >= 0.5 * len(accs) and len(accs & m) >= 0.5 * len(m)), None)
            prev = next((x for x in groups if _same(x["members"], m)), None)
            if prev is None:
                prev = {"members": set(m), "first": run["at"], "ring": match, "row": g, "run": run}
                groups.append(prev)
            else:
                prev["members"] |= m
                if prev["ring"] is None and match:
                    prev["ring"] = match
                if g.score >= prev["row"].score:
                    prev["row"], prev["run"] = g, run
            if match in truth and match not in caught:
                caught[match] = run["at"]
    by_type = {}
    kinds = df[df.ring_id.notna()].groupby("ring_id").scenario.first()
    for rid, kind in kinds.items():
        if rid not in truth:
            continue
        b = by_type.setdefault(kind, {"rings": 0, "caught": 0, "hours_to_catch": []})
        b["rings"] += 1
        if rid in caught:
            b["caught"] += 1
            b["hours_to_catch"].append(round((caught[rid] - ring_start[rid]).total_seconds() / 3600, 1))
    return {
        "true_rings": len(truth),
        "caught": len(caught),
        "flagged_groups": len(groups),
        "false_groups": sum(1 for g in groups if g["ring"] is None),
        "caught_at": caught,
        "earlier_ring_groups": sum(1 for g in groups if g["ring"] is not None and g["ring"] not in truth),
        "by_type": by_type,
        "groups": groups,
    }


def pick_stream_threshold(runs: list, df: pd.DataFrame) -> float:
    best = (-1, 1e9, 1.0)
    for t in np.round(np.arange(0.3, 0.95, 0.01), 2):
        r = evaluate_stream(runs, df, float(t))
        if (r["caught"], -r["false_groups"]) > (best[0], -best[1]):
            best = (r["caught"], r["false_groups"], float(t))
    return best[2]
