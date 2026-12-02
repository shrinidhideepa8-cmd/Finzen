"""Train FinGuard and run the four measured experiments.

  python -m pipeline.train            (from the repo root, ~1 minute)

Splits (12 weeks of data):
  train       weeks 1-6
  validation  weeks 7-8   -> choose the anomaly weight, alert threshold, ring threshold
  test        weeks 9-12  -> measured once; contains two tactics never seen before

Writes everything the API and dashboard need to artifacts/.
"""
from __future__ import annotations

import json
import pickle
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import train_test_split

from finguard import costs, explain, rings
from finguard.features import FEATURES, FeatureState, to_record
from finguard.generator import NEW_TACTICS_FROM_WEEK, generate
from finguard import model as fm

ART = Path(__file__).resolve().parents[1] / "artifacts"
NEW = {"slow_ring", "sim_swap"}


def metrics_at(y, risk, t):
    y = np.asarray(y).astype(bool)
    alert = np.asarray(risk) >= t
    return {
        "roc_auc": round(float(roc_auc_score(y, risk)), 4),
        "pr_auc": round(float(average_precision_score(y, risk)), 4),
        "recall": round(float((alert & y).sum() / max(1, y.sum())), 4),
        "precision": round(float((alert & y).sum() / max(1, alert.sum())), 4),
    }


def per_scenario(df, risk, t):
    out = {}
    for s, g in df[df.is_fraud == 1].groupby("scenario"):
        out[s] = {"transactions": int(len(g)), "recall": round(float((risk[g.index] >= t).mean()), 3), "new_tactic": s in NEW}
    return out


def main():
    t0 = time.time()
    ART.mkdir(exist_ok=True)
    df = generate()
    print(f"generated {len(df):,} transactions, fraud {df.is_fraud.mean():.2%}")

    # one pass through the online feature code, saving a checkpoint before the test weeks
    state = FeatureState()
    feats, checkpoint = [], None
    first_test = df.index[df.week >= NEW_TACTICS_FROM_WEEK][0]
    for i, r in zip(df.index, df.to_dict("records")):
        if i == first_test:
            checkpoint = pickle.dumps(state)
        feats.append(state.process(to_record(r)))
    X = pd.DataFrame(feats, columns=FEATURES, index=df.index)
    y = df.is_fraud

    tr, va, te = df.week <= 6, (df.week >= 7) & (df.week <= 8), df.week >= NEW_TACTICS_FROM_WEEK

    # ---------------------------------------------------------------- experiment 1: random vs time split
    idx_tr, idx_te = train_test_split(df.index, test_size=0.3, stratify=y, random_state=7)
    m_rand = fm.fit(X.loc[idx_tr], y.loc[idx_tr])
    r_rand = m_rand.forest_proba(X.loc[idx_te])
    random_split = metrics_at(y.loc[idx_te], r_rand, 0.5)
    random_split["note"] = "shuffled 70/30 split: test rows sit between training rows in time"

    m = fm.fit(X[tr], y[tr])
    best = None
    for w in (0.0, 0.1, 0.2, 0.3):
        m.anomaly_weight = w
        ap = average_precision_score(y[va], m.risk(X[va]))
        if best is None or ap > best[0]:
            best = (ap, w)
    m.anomaly_weight = best[1]
    val_risk = pd.Series(m.risk(X[va]), index=df.index[va])
    m.threshold = costs.best_threshold(val_risk, y[va], df.amount[va])
    print(f"anomaly weight {m.anomaly_weight}, money-optimal threshold {m.threshold}")

    # final model: retrain on weeks 1-8 with the chosen settings, then test once on weeks 9-12
    final = fm.fit(X[tr | va], y[tr | va])
    final.anomaly_weight, final.threshold = m.anomaly_weight, m.threshold
    risk = pd.Series(final.risk(X), index=df.index)
    test_risk = risk[te]
    time_split = metrics_at(y[te], test_risk, final.threshold)
    time_split["note"] = "train weeks 1-8, test weeks 9-12 (includes two new tactics)"
    scen = per_scenario(df[te], risk, final.threshold)
    old_mask = te & df.is_fraud.eq(1) & ~df.scenario.isin(NEW)
    new_mask = te & df.scenario.isin(NEW)
    time_split["recall_known_tactics"] = round(float((risk[old_mask] >= final.threshold).mean()), 3)
    time_split["recall_new_tactics"] = round(float((risk[new_mask] >= final.threshold).mean()), 3)
    # the same random-split protocol evaluated on the test weeks only, for a like-for-like view
    print("random split", random_split)
    print("time split", time_split)

    # ---------------------------------------------------------------- experiment 3: money
    money = {
        "review_cost": costs.REVIEW_COST,
        "friction_cost": costs.FRICTION_COST,
        "chosen_threshold": final.threshold,
        "at_chosen": costs.outcome(test_risk, y[te], df.amount[te], final.threshold),
        "at_0_5": costs.outcome(test_risk, y[te], df.amount[te], 0.5),
        "no_model_loss": round(float(df.amount[te & df.is_fraud.eq(1)].sum()), 2),
        "test_days": int((df.timestamp[te].max() - df.timestamp[te].min()).days) + 1,
    }
    print("money", {k: money[k] for k in ("chosen_threshold", "no_model_loss")}, money["at_chosen"]["net_saving"], money["at_0_5"]["net_saving"])

    # ---------------------------------------------------------------- experiment 2: rings
    def ring_candidates(mask):
        part = df[mask]
        G = rings.build_account_graph(part)
        comms = rings.detect_communities(G)
        return part, G, rings.score_rings(part, G, comms, risk)

    va_part, _, va_cands = ring_candidates(va)
    ring_t = rings.pick_ring_threshold(va_cands, va_part) if len(va_cands) else 0.5
    te_part, G_te, te_cands = ring_candidates(te)
    flagged = te_cands.score >= ring_t
    ring_eval = rings.match_rings(te_cands, te_part, flagged)
    ring_eval["threshold"] = ring_t
    # fraud the transaction model missed but ring detection caught
    flagged_accounts = set().union(*te_cands[flagged].members) if flagged.any() else set()
    missed_by_tx = te_part[(te_part.is_fraud == 1) & (risk[te_part.index] < final.threshold)]
    rescued = missed_by_tx[missed_by_tx.account_id.isin(flagged_accounts)]
    ring_eval["fraud_tx_missed_by_model"] = int(len(missed_by_tx))
    ring_eval["rescued_by_rings"] = int(len(rescued))
    ring_eval["rescued_amount"] = round(float(rescued.amount.sum()), 2)
    truth_per_ring = te_part[te_part.ring_id.notna()].groupby("ring_id").scenario.first().to_dict()
    ring_eval["by_type"] = {
        s: {"rings": sum(1 for v in truth_per_ring.values() if v == s), "caught": sum(1 for r, v in truth_per_ring.items() if v == s and r in ring_eval["caught_ids"])}
        for s in sorted(set(truth_per_ring.values()))
    }
    print("rings", {k: v for k, v in ring_eval.items() if k != "caught_ids"})

    ring_list = []
    truth_by_comm = {c: r for r, c in ring_eval["caught_ids"].items()}
    for _, g in te_cands[flagged].iterrows():
        lay = rings.ring_layout(G_te, g.members)
        member_tx = te_part[te_part.account_id.isin(g.members)]
        ring_list.append({
            "id": f"G{int(g.community):03d}",
            "size": int(g["size"]), "score": float(g.score), "density": float(g.density),
            "shared_device_links": int(g.shared_device_links), "shared_ip_links": int(g.shared_ip_links),
            "young_share": float(g.young_share), "transactions": int(g.transactions), "amount": float(g.amount),
            "first_seen": str(member_tx.timestamp.min()), "last_seen": str(member_tx.timestamp.max()),
            "true_ring": truth_by_comm.get(int(g.community)),
            "true_type": truth_per_ring.get(truth_by_comm.get(int(g.community))),
            "fraud_share": round(float(member_tx.is_fraud.mean()), 3),
            **lay,
        })

    # ---------------------------------------------------------------- explanations + artifacts
    reference = explain.fit_reference(X[(tr | va) & y.eq(0)])
    imp = fm.importances(final)
    joblib.dump({"model": final, "reference": reference, "importance": imp, "ring_threshold": ring_t}, ART / "model.joblib", compress=3)
    (ART / "state_before_test.pkl").write_bytes(checkpoint)

    stream = df[te][["transaction_id", "timestamp", "account_id", "device_id", "ip_address", "merchant_id",
                     "merchant_category", "amount", "channel", "transaction_type", "city", "is_fraud", "scenario", "ring_id"]].copy()
    stream["timestamp"] = stream.timestamp.astype(str)
    stream["ring_id"] = stream.ring_id.fillna("")
    stream.to_csv(ART / "test_stream.csv.gz", index=False, compression="gzip")

    scores = {"risk": [round(float(v), 4) for v in test_risk], "fraud": [int(v) for v in y[te]], "amount": [float(v) for v in df.amount[te]]}
    (ART / "test_scores.json").write_text(json.dumps(scores))
    (ART / "rings.json").write_text(json.dumps(ring_list, indent=1))

    report = {
        "dataset": {
            "transactions": int(len(df)), "fraud_rate": round(float(df.is_fraud.mean()), 4),
            "accounts": int(df.account_id.nunique()), "weeks": 12,
            "by_scenario": df[df.is_fraud == 1].scenario.value_counts().to_dict(),
            "split": {"train": "weeks 1-6", "validation": "weeks 7-8", "test": "weeks 9-12"},
            "test_transactions": int(te.sum()), "test_fraud": int(y[te].sum()),
        },
        "random_split": random_split,
        "time_split": time_split,
        "per_scenario": scen,
        "anomaly_weight": final.anomaly_weight,
        "money": money,
        "rings": {k: v for k, v in ring_eval.items() if k != "caught_ids"},
        "feature_importance": imp,
        "train_seconds": round(time.time() - t0, 1),
    }
    (ART / "metrics.json").write_text(json.dumps(report, indent=2))
    print(f"done in {report['train_seconds']} s")


if __name__ == "__main__":
    main()
