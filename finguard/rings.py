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


def build_account_graph(df: pd.DataFrame) -> nx.Graph:
    G = nx.Graph()
    links: dict[tuple, dict] = defaultdict(lambda: {"device": 0, "ip": 0, "merchant": 0})

    def link(groups: pd.Series, kind: str, limit: int):
        for key, accounts in groups.items():
            accs = sorted(set(accounts))
            if 2 <= len(accs) <= limit:
                for a, b in combinations(accs, 2):
                    links[(a, b)][kind] += 1

    link(df.groupby("device_id").account_id.unique(), "device", MAX_DEVICE_ACCOUNTS)
    link(df.groupby("ip_address").account_id.unique(), "ip", MAX_IP_ACCOUNTS)
    link(df.groupby("merchant_id").account_id.unique(), "merchant", RARE_MERCHANT_ACCOUNTS)

    for (a, b), k in links.items():
        # a shared merchant alone is weak evidence; shared hardware is strong
        w = 3.0 * k["device"] + 2.0 * k["ip"] + 1.0 * k["merchant"]
        if k["device"] or k["ip"] or k["merchant"] >= 1:
            G.add_edge(a, b, weight=w, **k)
    return G


def detect_communities(G: nx.Graph, seed: int = 7) -> list[set]:
    """Louvain community detection over the whole account graph.

    An alternative, taking small connected clusters whole and running Louvain
    only on large ones, was compared on the non-test weeks and caught fewer
    rings (1 of 2 vs 2 of 2 in weeks 5-6), so this simpler version is used.
    """
    if G.number_of_edges() == 0:
        return []
    comms = nx.community.louvain_communities(G, weight="weight", resolution=1.0, seed=seed)
    return [c for c in comms if len(c) >= MIN_RING_SIZE]


def score_rings(df: pd.DataFrame, G: nx.Graph, communities: list[set], tx_risk: pd.Series) -> pd.DataFrame:
    """One row per candidate group with the signals behind its score."""
    rows = []
    acc_first = df.groupby("account_id").timestamp.min()
    window_end = df.timestamp.max()
    for i, members in enumerate(communities):
        sub = G.subgraph(members)
        n = len(members)
        density = nx.density(sub)
        shared_devices = sum(1 for _, _, d in sub.edges(data=True) if d["device"])
        shared_ips = sum(1 for _, _, d in sub.edges(data=True) if d["ip"])
        txs = df[df.account_id.isin(members)]
        risk = tx_risk.loc[txs.index]
        young = float(((window_end - acc_first.loc[list(members)]).dt.days < 21).mean())
        # each signal is in [0, 1]; the weights are simple and explainable
        score = (
            0.35 * density
            + 0.25 * min(1.0, (shared_devices + shared_ips) / (2 * n))
            + 0.15 * young
            + 0.25 * float(risk.quantile(0.75))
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
