"""Train FinGuard and run every measured experiment.

  python -m pipeline.train             one full run (seed 42) + 4 more seeds for ranges
  python -m pipeline.train --quick     seed 42 only

Timeline (12 weeks of payments):
  weeks 1-6   training while choosing settings
  weeks 7-8   validation: choose the hold line, the ring threshold, and check
              the drift alarm stays quiet
  weeks 9-12  test, measured once; contains two tactics never seen before

Labels are only used once a report would have reached the bank
(generator.known_labels). Scores are always checked against the truth.

Writes everything the API and dashboard need to artifacts/.
"""
from __future__ import annotations

import argparse
import json
import pickle
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import train_test_split

from finguard import costs, drift, explain, rings
from finguard import model as fm
from finguard.features import FEATURES, FeatureState, to_record
from finguard.generator import START, WEEKS, Config, generate, known_labels

ART = Path(__file__).resolve().parents[1] / "artifacts"
NEW = {"slow_ring", "sim_swap"}
W = lambda n: pd.Timestamp(START) + pd.Timedelta(weeks=n - 1)  # start of week n
END = W(WEEKS + 1)
SEEDS = [42, 7, 11, 23, 99]


def metrics_at(y, risk, t):
    y = np.asarray(y).astype(bool)
    alert = np.asarray(risk) >= t
    return {
        "roc_auc": round(float(roc_auc_score(y, risk)), 4),
        "pr_auc": round(float(average_precision_score(y, risk)), 4),
        "recall": round(float((alert & y).sum() / max(1, y.sum())), 4),
        "precision": round(float((alert & y).sum() / max(1, alert.sum())), 4),
    }


def recall(mask, risk, t):
    return round(float((risk[mask] >= t).mean()), 3) if mask.any() else None


def run(seed: int, save: bool = False) -> dict:
    t0 = time.time()
    df = generate(Config(seed=seed))
    y = df.is_fraud

    # one pass through the online feature code; checkpoint before the test weeks
    state, feats, checkpoint = FeatureState(), [], None
    first_test = df.index[df.timestamp >= W(9)][0]
    for i, r in zip(df.index, df.to_dict("records")):
        if i == first_test:
            checkpoint = pickle.dumps(state)
        feats.append(state.process(to_record(r)))
    X = pd.DataFrame(feats, columns=FEATURES, index=df.index)

    tr = df.timestamp < W(7)
    va = (df.timestamp >= W(7)) & (df.timestamp < W(9))
    te = df.timestamp >= W(9)

    # ------------------------------------------------ 1. shuffled vs time split
    eventual = known_labels(df, END + pd.Timedelta(days=90))
    i_tr, i_te = train_test_split(df.index, test_size=0.3, stratify=y, random_state=7)
    m_rand = fm.fit(X.loc[i_tr], eventual.loc[i_tr], seed=seed)
    random_split = metrics_at(y.loc[i_te], m_rand.risk(X.loc[i_te]), 0.5)

    # ------------------------------------------------ 2. validation: choose settings
    def fit_at(cut, hold, n_estimators=250):
        """Model as deployed at `cut`: labels known then, newest `hold` weeks held back."""
        past = df.timestamp < cut
        cal = (df.timestamp[past] >= cut - pd.Timedelta(weeks=hold)).to_numpy()
        m = fm.fit(X[past], known_labels(df[past], cut), seed=seed, calibrate_from=cal, n_estimators=n_estimators)
        m.trained_until, m.held_back_weeks = str((cut - pd.Timedelta(weeks=hold)).date()), hold
        return m

    y_val_known = known_labels(df[va], W(9))          # what the bank knew when choosing
    maturity = {}
    for hold in (0, 1, 2):
        mh = fit_at(W(7), hold)
        rv = pd.Series(mh.risk(X[va]), index=df.index[va])
        th = costs.best_threshold(rv, y_val_known, df.amount[va])
        maturity[hold] = {"model": mh, "risk": rv, "threshold": th,
                          "net_saving": costs.outcome(rv, y_val_known, df.amount[va], th)["net_saving"],
                          "recall_true": round(float((rv[y[va].eq(1)] >= th).mean()), 3)}
    hold = max((1, 2), key=lambda h: maturity[h]["net_saving"])   # bands need at least one week
    m_val, risk_val, threshold = maturity[hold]["model"], maturity[hold]["risk"], maturity[hold]["threshold"]
    maturity_report = {h: {k: v for k, v in d.items() if k in ("threshold", "net_saving", "recall_true")} for h, d in maturity.items()}
    maturity_report["chosen"] = hold

    # drift alarm, validated the same way it is deployed: a model trained on
    # weeks 1-4 is "live" from week 5; week 6 gives the calm rate; weeks 7-8 are
    # watched for false alarms
    w5 = df.timestamp < W(5)
    m4 = fit_at(W(5), hold, n_estimators=150)
    live4 = pd.Series(m4.risk(X[~w5 & (df.timestamp < W(9))]), index=df.index[~w5 & (df.timestamp < W(9))])
    cases4 = drift.missed_cases(df, live4, threshold)
    calm4 = cases4[(cases4.day >= W(6)) & (cases4.day < W(7))]
    mon_val = drift.fit(X[w5 & known_labels(df, W(5)).eq(1)], calm4, 7)
    drift_val = drift.daily(mon_val, cases4, X, pd.date_range(W(7), W(9) - pd.Timedelta(days=1)))

    runs_val = rings.stream(df, risk_val, W(7), W(9), not_before=W(7))
    ring_t = rings.pick_stream_threshold(runs_val, df[va])

    # ------------------------------------------------ 3. deployment: weekly retraining
    models = {}
    for wk in range(9, WEEKS + 1):
        m = fit_at(W(wk), hold)
        m.threshold = threshold
        models[wk] = m
    static = models[9]
    risk_static = pd.Series(static.risk(X[te]), index=df.index[te])
    risk_cont = pd.concat([pd.Series(models[wk].risk(X[df.week == wk]), index=df.index[df.week == wk]) for wk in range(9, WEEKS + 1)])
    band_cont = pd.concat([pd.Series(models[wk].band(risk_cont[df.week == wk]), index=df.index[df.week == wk]) for wk in range(9, WEEKS + 1)])
    risk = risk_cont  # what the deployed system actually used

    def split_report(r):
        rep = metrics_at(y[te], r, threshold)
        rep["recall_known_tactics"] = recall(te & y.eq(1) & ~df.scenario.isin(NEW), r.reindex(df.index), threshold)
        rep["recall_new_tactics"] = recall(te & df.scenario.isin(NEW), r.reindex(df.index), threshold)
        rep["false_alerts_per_day"] = round(float(((r >= threshold) & y[te].eq(0)).sum() / 28), 2)
        return rep

    time_split = split_report(risk_cont)
    static_split = split_report(risk_static)

    per_scenario = {}
    full = risk.reindex(df.index)
    for s, g in df[te & y.eq(1)].groupby("scenario"):
        per_scenario[s] = {"transactions": int(len(g)), "recall": recall(df.index.isin(g.index), full, threshold), "new_tactic": s in NEW}
    lookalikes = {}
    for s, g in df[te & df.lookalike.ne("none")].groupby("lookalike"):
        lookalikes[s] = {"transactions": int(len(g)), "held": round(float((full[g.index] >= threshold).mean()), 3)}

    weekly = []
    for wk in range(9, WEEKS + 1):
        mk = df.week == wk
        row = {"week": wk, "labels_known": models[wk].labels_used}
        for name, r in (("static", risk_static), ("continual", risk_cont)):
            rr = r.reindex(df.index)
            row[name] = {
                "recall": recall(mk & y.eq(1), rr, threshold),
                "recall_new": recall(mk & df.scenario.isin(NEW), rr, threshold),
                "net_saving": costs.outcome(rr[mk], y[mk], df.amount[mk], threshold)["net_saving"],
            }
        weekly.append(row)

    # ------------------------------------------------ 4. confidence bands (conformal)
    def coverage(mask, want):
        return round(float((band_cont[mask[te]] == want).mean()), 3) if mask[te].any() else None

    val_band = m_val.band(risk_val)
    conformal = {
        "alpha": fm.ALPHA,
        "validation": {
            "fraud_in_fraud_band": round(float((val_band[y[va].to_numpy() == 1] == "fraud").mean()), 3),
            "genuine_in_genuine_band": round(float((val_band[y[va].to_numpy() == 0] == "genuine").mean()), 3),
        },
        "test": {
            "fraud_in_fraud_band_known": coverage(y.eq(1) & ~df.scenario.isin(NEW), "fraud"),
            "fraud_in_fraud_band_new": coverage(df.scenario.isin(NEW), "fraud"),
            "genuine_in_genuine_band": coverage(y.eq(0), "genuine"),
            "unsure_share": round(float((band_cont == "unsure").mean()), 3),
            "fraud_share_of_unsure": round(float(y[band_cont.index[band_cont == "unsure"]].mean()), 3),
        },
        "lines": {wk: {"fraud": m.fraud_line, "genuine": m.genuine_line} for wk, m in models.items()},
    }

    # ------------------------------------------------ 5. drift alarm
    live = pd.concat([risk_val, risk_cont])          # what was live from week 7 on
    cases = drift.missed_cases(df, live, threshold)
    calm = cases[(cases.day >= W(8)) & (cases.day < W(9))]
    mon = drift.fit(X[(df.timestamp < W(9)) & known_labels(df, W(9)).eq(1)], calm, 7)
    drift_test = drift.daily(mon, cases, X, pd.date_range(W(9), END - pd.Timedelta(days=1)))
    first_new = df[te & df.scenario.isin(NEW)].timestamp.min()
    alarm_days = [d["day"] for d in drift_test if d["alarm"]]
    drift_report = {
        "validation_alarm_days": sum(d["alarm"] for d in drift_val),
        "validation_days": len(drift_val),
        "test_alarm_days": len(alarm_days),
        "test_days": len(drift_test),
        "first_new_tactic": str(first_new),
        "first_alarm": alarm_days[0] if alarm_days else None,
        "calm_missed_per_day": round(mon.per_day, 2), "window_days": drift.WINDOW_DAYS,
    }

    # ------------------------------------------------ 6. rings, past-only
    risk_for_rings = pd.concat([risk_val, risk_cont])
    runs = rings.stream(df, risk_for_rings, W(9), END, not_before=W(7))
    rev = rings.evaluate_stream(runs, df[va | te], ring_t)
    missed = df[te & y.eq(1) & (full < threshold)]
    rescued_idx = set()
    for g in rev["groups"]:
        later = missed[missed.account_id.isin(g["members"]) & (missed.timestamp >= g["first"])]
        rescued_idx |= set(later.index)
    rescued = df.loc[sorted(rescued_idx)]
    ring_report = {
        "true_rings": sum(v["rings"] for v in rev["by_type"].values()),
        "caught": len(rev["caught_at"]),
        "flagged_groups": rev["flagged_groups"],
        "false_groups": rev["false_groups"],
        "earlier_ring_groups": rev["earlier_ring_groups"],
        "threshold": ring_t,
        "by_type": {k: {**v, "hours_to_catch": v["hours_to_catch"]} for k, v in rev["by_type"].items()},
        "fraud_tx_missed_by_model": int(len(missed)),
        "rescued_by_rings": int(len(rescued)),
        "rescued_amount": round(float(rescued.amount.sum()), 2),
        "every_hours": 6, "window_days": 14,
    }

    # ------------------------------------------------ 7. money
    money = {
        "review_cost": costs.REVIEW_COST, "friction_cost": costs.FRICTION_COST,
        "chosen_threshold": threshold,
        "at_chosen": costs.outcome(risk_cont, y[te], df.amount[te], threshold),
        "at_0_5": costs.outcome(risk_cont, y[te], df.amount[te], 0.5),
        "static_at_chosen": costs.outcome(risk_static, y[te], df.amount[te], threshold),
        "no_model_loss": round(float(df.amount[te & y.eq(1)].sum()), 2),
        "test_days": 28,
    }

    report = {
        "seed": seed,
        "dataset": {
            "transactions": int(len(df)), "fraud_rate": round(float(y.mean()), 4),
            "accounts": int(df.account_id.nunique()), "weeks": WEEKS,
            "by_scenario": df[y.eq(1)].scenario.value_counts().to_dict(),
            "lookalikes": df[df.lookalike.ne("none")].lookalike.value_counts().to_dict(),
            "reported_share": round(float(df.reported_at[y.eq(1)].notna().mean()), 3),
            "false_disputes": int((df.reported_at.notna() & y.eq(0)).sum()),
            "median_report_days": round(float(((df.reported_at - df.timestamp).dt.total_seconds() / 86400)[y.eq(1)].median()), 1),
            "split": {"train": "weeks 1-6", "validation": "weeks 7-8", "test": "weeks 9-12"},
            "test_transactions": int(te.sum()), "test_fraud": int(y[te].sum()),
        },
        "random_split": random_split,
        "time_split": time_split,
        "static_split": static_split,
        "per_scenario": per_scenario,
        "lookalikes_held": lookalikes,
        "weekly": weekly,
        "label_maturity": maturity_report,
        "conformal": conformal,
        "drift": drift_report,
        "money": money,
        "rings": ring_report,
        "feature_importance": fm.importances(static),
        "train_seconds": round(time.time() - t0, 1),
    }
    print(f"seed {seed}: {report['train_seconds']} s  auc {time_split['roc_auc']}  recall {time_split['recall']}  "
          f"precision {time_split['precision']}  new {static_split['recall_new_tactics']}->{time_split['recall_new_tactics']}  "
          f"rings {ring_report['caught']}/{ring_report['true_rings']} false {ring_report['false_groups']}  "
          f"drift val {drift_report['validation_alarm_days']} test {drift_report['test_alarm_days']}")

    if save:
        _save(df, X, models, mon, ring_t, checkpoint, risk_cont, band_cont, rev, runs, drift_val + drift_test, report)
    return report


def _save(df, X, models, mon, ring_t, checkpoint, risk_cont, band_cont, rev, runs, drift_days, report):
    ART.mkdir(exist_ok=True)
    for old in ART.glob("*"):
        old.unlink()
    past_genuine = (df.timestamp < W(9)) & known_labels(df, W(9)).eq(0)
    reference = explain.fit_reference(X[past_genuine])
    joblib.dump({"models": models, "reference": reference, "importance": fm.importances(models[9]),
                 "drift": mon, "ring_threshold": ring_t}, ART / "model.joblib", compress=3)
    (ART / "state_before_test.pkl").write_bytes(checkpoint)

    te = df.timestamp >= W(9)
    cols = ["transaction_id", "timestamp", "account_id", "device_id", "ip_address", "merchant_id", "merchant_category",
            "amount", "channel", "transaction_type", "city", "is_fraud", "scenario", "ring_id", "lookalike", "week"]
    stream = df[te][cols].copy()
    stream["timestamp"] = stream.timestamp.astype(str)
    stream["ring_id"] = stream.ring_id.fillna("")
    stream.to_csv(ART / "test_stream.csv.gz", index=False, compression="gzip")

    (ART / "test_scores.json").write_text(json.dumps({
        "risk": [round(float(v), 4) for v in risk_cont], "fraud": [int(v) for v in df.is_fraud[te]],
        "amount": [float(v) for v in df.amount[te]], "band": [str(b)[0] for b in band_cont],
    }))

    out = []
    truth_kind = df[df.ring_id.notna()].groupby("ring_id").scenario.first().to_dict()
    for k, g in enumerate(sorted(rev["groups"], key=lambda g: g["first"])):
        row, run = g["row"], g["run"]
        part = df.loc[run["part_index"]]
        member_tx = part[part.account_id.isin(row.members)]
        out.append({
            "id": f"G{k + 1:02d}",
            "detected_at": str(g["first"]),
            "size": int(row["size"]), "score": float(row.score), "density": float(row.density),
            "shared_device_links": int(row.shared_device_links), "shared_ip_links": int(row.shared_ip_links),
            "young_share": float(row.young_share), "funnel": float(row.funnel), "risk_p75": float(row.risk_p75),
            "transactions": int(len(member_tx)), "amount": round(float(member_tx.amount.sum()), 2),
            "first_seen": str(member_tx.timestamp.min()), "last_seen": str(member_tx.timestamp.max()),
            "members": sorted(row.members),
            "true_ring": g["ring"], "true_type": truth_kind.get(g["ring"]),
            "lookalike": (member_tx.lookalike[member_tx.lookalike.ne("none")].mode().iloc[0]
                          if member_tx.lookalike.ne("none").any() else None),
            "fraud_share": round(float(member_tx.is_fraud.mean()), 3),
            **rings.ring_layout(run["graph"], row.members),
        })
    (ART / "rings.json").write_text(json.dumps(out, indent=1))
    (ART / "drift_days.json").write_text(json.dumps(drift_days, indent=1, default=float))
    (ART / "metrics.json").write_text(json.dumps(report, indent=2, default=str))


def summarise(reports: list) -> dict:
    pick = {
        "roc_auc": lambda r: r["time_split"]["roc_auc"],
        "recall": lambda r: r["time_split"]["recall"],
        "precision": lambda r: r["time_split"]["precision"],
        "recall_new_static": lambda r: r["static_split"]["recall_new_tactics"],
        "recall_new_continual": lambda r: r["time_split"]["recall_new_tactics"],
        "net_saving_lakh": lambda r: round(r["money"]["at_chosen"]["net_saving"] / 1e5, 2),
        "extra_vs_0_5_lakh": lambda r: round((r["money"]["at_chosen"]["net_saving"] - r["money"]["at_0_5"]["net_saving"]) / 1e5, 2),
        "rings_caught_share": lambda r: round(r["rings"]["caught"] / max(1, r["rings"]["true_rings"]), 3),
        "false_ring_groups": lambda r: r["rings"]["false_groups"],
        "drift_alarm_days_validation": lambda r: r["drift"]["validation_alarm_days"],
        "drift_alarm_days_test": lambda r: r["drift"]["test_alarm_days"],
        "conformal_fraud_known": lambda r: r["conformal"]["test"]["fraud_in_fraud_band_known"],
        "conformal_fraud_new": lambda r: r["conformal"]["test"]["fraud_in_fraud_band_new"],
        "shuffled_roc_auc": lambda r: r["random_split"]["roc_auc"],
    }
    out = {"seeds": [r["seed"] for r in reports]}
    for k, f in pick.items():
        v = np.array([f(r) for r in reports], float)
        out[k] = {"mean": round(float(v.mean()), 4), "min": round(float(v.min()), 4), "max": round(float(v.max()), 4)}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    reports = [run(SEEDS[0], save=True)]
    if not args.quick:
        reports += [run(s) for s in SEEDS[1:]]
    m = json.loads((ART / "metrics.json").read_text())
    m["across_seeds"] = summarise(reports)
    (ART / "metrics.json").write_text(json.dumps(m, indent=2, default=str))
    print(json.dumps(m["across_seeds"], indent=1))


if __name__ == "__main__":
    main()
