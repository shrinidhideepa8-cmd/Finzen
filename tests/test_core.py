import datetime as dt
import re

import networkx as nx
import numpy as np
import pandas as pd
import pytest

from finguard import costs, rings
from finguard.features import FEATURES, FeatureState, WindowedDistinct, build_feature_table, to_record
from finguard.generator import Config, NEW_TACTICS_FROM_WEEK, generate


@pytest.fixture(scope="module")
def small():
    return generate(Config(n_accounts=300, n_merchants=80, seed=3))


def test_ids_do_not_reveal_fraud(small):
    # every account / device / merchant ID has the same shape whether fraud or not
    for col, pattern in [("account_id", r"^AC\d{6}$"), ("device_id", r"^DV\d{7}$"), ("merchant_id", r"^MR\d{5}$")]:
        assert small[col].str.match(pattern).all(), col
    # transaction IDs follow time order, not the order rows were generated in
    assert (small.transaction_id == [f"TX{i:07d}" for i in range(1, len(small) + 1)]).all()


def test_new_tactics_only_in_late_weeks(small):
    new = small[small.scenario.isin(["slow_ring", "sim_swap"])]
    assert len(new) > 0
    assert new.week.min() >= NEW_TACTICS_FROM_WEEK


def test_features_never_see_the_future(small):
    """Features for the first half must not change when the second half is added."""
    half = small.iloc[: len(small) // 2]
    full_X, _ = build_feature_table(small)
    half_X, _ = build_feature_table(half)
    pd.testing.assert_frame_equal(full_X.iloc[: len(half)], half_X)


def test_features_are_pure_and_ordered():
    s = FeatureState()
    t0 = dt.datetime(2026, 6, 1, 10, 0)
    tx = lambda mins, amt, dev="D1": {"timestamp": pd.Timestamp(t0 + dt.timedelta(minutes=mins)), "account_id": "A1", "device_id": dev,
                                       "ip_address": "1.1.1.1", "merchant_id": "M1", "city": "Pune", "amount": amt,
                                       "channel": "upi", "transaction_type": "purchase"}
    f1 = s.process(to_record(tx(0, 100)))
    assert f1["account_tx_count"] == 0 and f1["new_device"] == 1
    before = s.features(to_record(tx(10, 900)))
    again = s.features(to_record(tx(10, 900)))
    assert before == again  # features() does not change the state
    f2 = s.process(to_record(tx(10, 900)))
    assert f2["tx_last_1h"] == 1 and f2["amount_vs_usual"] == pytest.approx(900 / 101)
    f3 = s.process(to_record(tx(20, 50, dev="D2")))
    assert f3["new_device"] == 1 and f3["tx_last_1h"] == 2
    assert f3["hour"] == pytest.approx(10 + 20 / 60)


def test_windowed_distinct_forgets_old_accounts():
    w = WindowedDistinct(window=100)
    w.add("ip", 0, "A")
    w.add("ip", 50, "B")
    assert w.count("ip", 60) == 2
    assert w.count("ip", 120) == 1  # A expired
    assert w.count("ip", 120, include="C") == 2


def test_money_outcome():
    risk = [0.9, 0.8, 0.3, 0.1]
    fraud = [1, 0, 1, 0]
    amount = [10000, 500, 4000, 200]
    o = costs.outcome(risk, fraud, amount, 0.5, review_cost=150, friction_cost=100)
    assert o["alerts"] == 2 and o["true_alerts"] == 1 and o["false_alerts"] == 1 and o["missed"] == 1
    assert o["net_saving"] == 10000 - 2 * 150 - 100
    assert costs.best_threshold(risk, fraud, amount) <= 0.3  # catching the ₹4,000 fraud is worth one more review


def test_ring_detection_finds_a_planted_ring():
    rows, t = [], pd.Timestamp("2026-06-01 12:00")
    for i in range(6):  # ring: 6 accounts on 2 phones, 1 network, 1 merchant
        rows.append(dict(timestamp=t, account_id=f"R{i}", device_id=f"D{i % 2}", ip_address="9.9.9.9", merchant_id="M0", amount=5000.0))
    for i in range(30):  # honest customers; families of two share a phone, as in real life
        rows.append(dict(timestamp=t, account_id=f"H{i}", device_id=f"HD{i // 2}", ip_address=f"8.8.8.{i}", merchant_id=f"HM{i}", amount=500.0))
    df = pd.DataFrame(rows)
    G = rings.build_account_graph(df)
    comms = rings.detect_communities(G)
    assert any({f"R{i}" for i in range(6)} == c for c in comms)
    assert not any(any(a.startswith("H") for a in c) for c in comms)


# ---------------------------------------------------------------- v3
from finguard import drift
from finguard import model as fm
from finguard.generator import known_labels


def test_reports_arrive_late_and_imperfectly(small):
    rep = small[small.reported_at.notna()]
    assert (rep.reported_at > rep.timestamp).all()                 # never before the payment
    fraud = small[small.is_fraud == 1]
    assert 0.8 < fraud.reported_at.notna().mean() < 0.98          # some fraud never reported
    assert (small.reported_at.notna() & small.is_fraud.eq(0)).any()  # some genuine payments disputed
    cut = small.timestamp.quantile(0.5)
    known = known_labels(small, cut)
    assert known[small.timestamp >= cut].sum() == 0                # nothing known about the future


def test_lookalikes_are_genuine(small):
    la = small[small.lookalike != "none"]
    assert len(la) and la.is_fraud.eq(0).all()


def test_conformal_quantile_covers():
    rng = np.random.default_rng(0)
    cal, new = rng.random(2000), rng.random(20000)
    q = fm.conformal_quantile(cal, 0.1)
    assert 0.88 < (new <= q).mean() < 0.93


def test_bands_are_three_way():
    m = fm.FraudModel(forest=None, fraud_line=0.6, genuine_line=0.1)
    assert list(m.band([0.05, 0.3, 0.9])) == ["genuine", "unsure", "fraud"]
    overlap = fm.FraudModel(forest=None, fraud_line=0.1, genuine_line=0.3)
    assert list(overlap.band([0.2])) == ["unsure"]                 # fits both classes


def test_ring_stream_only_uses_the_past(small):
    risk = pd.Series(0.0, index=small.index)
    start = small.timestamp.min() + pd.Timedelta(days=20)
    runs = rings.stream(small, risk, start, start + pd.Timedelta(days=1), every_hours=12)
    for run in runs:
        assert small.loc[run["part_index"]].timestamp.max() < run["at"]


def test_drift_alarm_fires_only_on_a_jump():
    X = pd.DataFrame(np.random.default_rng(1).random((200, len(FEATURES))), columns=FEATURES)
    calm = pd.DataFrame({"account_id": ["a"] * 14, "day": pd.date_range("2026-01-01", periods=14)})
    mon = drift.fit(X, calm, 14)                                   # one missed case a day
    assert not mon.status(8)["alarm"]
    assert mon.status(25)["alarm"]
