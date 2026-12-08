import json
from pathlib import Path

import pytest

ART = Path(__file__).resolve().parents[1] / "artifacts"
pytestmark = pytest.mark.skipif(not (ART / "model.joblib").exists(), reason="run `python -m pipeline.train` first")


@pytest.fixture(scope="module")
def client():
    from fastapi.testclient import TestClient

    from api.main import app

    with TestClient(app) as c:
        yield c


def test_health_and_report(client):
    assert client.get("/api/health").json()["ok"] is True
    r = client.get("/api/report").json()
    assert r["time_split"]["roc_auc"] < r["random_split"]["roc_auc"]  # the honest split is harder
    assert r["dataset"]["split"]["test"] == "weeks 9-12"


def test_rings(client):
    rings = client.get("/api/rings").json()
    assert rings and "nodes" not in rings[0]
    detail = client.get(f"/api/rings/{rings[0]['id']}").json()
    assert len(detail["nodes"]) == detail["size"] and detail["sample"]
    assert client.get("/api/rings/nope").status_code == 404


def test_what_if_reacts_to_risky_inputs(client):
    calm = client.post("/api/whatif", json={"amount": 900, "usual_amount": 1000, "hour": 13}).json()
    risky = client.post("/api/whatif", json={"amount": 60000, "usual_amount": 1000, "hour": 2, "new_device": True,
                                             "new_network": True, "transfer": True, "channel": "netbanking"}).json()
    assert risky["risk"] > calm["risk"] and risky["alert"] and not calm["alert"]
    assert any("phone or computer" in r for r in risky["reasons"])
    assert client.post("/api/whatif", json={"amount": -5}).status_code == 422


def test_live_feed_uses_weekly_models_and_bands(client):
    from api.main import feed
    assert len(feed.models) == 4
    ev = feed.score(feed.stream.iloc[0].to_dict())
    assert ev["band"] in {"fraud", "genuine", "unsure"}
    assert feed.snapshot()["model"]["trained_until"]


def test_ring_flags_wait_for_detection(client):
    import pandas as pd
    from api.main import feed
    ts = pd.to_datetime(feed.stream.timestamp)
    before, after = None, None
    for acc, (_, when) in feed.ring_of.items():
        rows = feed.stream[(feed.stream.account_id == acc)]
        t = ts[rows.index]
        if before is None and (t < pd.Timestamp(when)).any():
            before = rows[t < pd.Timestamp(when)].iloc[0].to_dict()
        if after is None and (t >= pd.Timestamp(when)).any():
            after = rows[t >= pd.Timestamp(when)].iloc[0].to_dict()
    assert before is not None and after is not None
    assert feed.score(before)["ring"] is None
    assert feed.score(after)["ring"] is not None


def test_learning_endpoint(client):
    r = client.get("/api/learning").json()
    assert len(r["weekly"]) == 4 and r["drift_days"]
    assert r["label_maturity"]["chosen"] in (1, 2)


def test_what_if_is_rate_limited(client):
    from api import main
    old, main.RATE_LIMIT = main.RATE_LIMIT, 3
    main._hits.clear()
    codes = [client.post("/api/whatif", json={"amount": 500}).status_code for _ in range(5)]
    main.RATE_LIMIT = old
    main._hits.clear()
    assert codes[:3] == [200] * 3 and codes[-1] == 429


def test_scores_match_report(client):
    s = client.get("/api/scores").json()
    r = client.get("/api/report").json()
    assert len(s["risk"]) == r["dataset"]["test_transactions"] == len(s["fraud"])
