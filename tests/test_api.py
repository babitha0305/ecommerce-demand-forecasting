import joblib
import pytest
from fastapi.testclient import TestClient

from edf import data, features, serve
from edf.models import DemandModel


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    tx, _ = data.clean(data.demo_transactions().rename(columns=data.COLS))
    feat = features.make_features(data.weekly_demand(tx, top_n=5))
    m = DemandModel(params={**DemandModel().params, "n_estimators": 20}).fit(feat.dropna(subset=["lag_1"]))
    last = feat["week"].max()
    path = tmp_path_factory.mktemp("m") / "model.joblib"
    joblib.dump({"model": m, "champion": "moving_average_4w",
                 "next_week_features": feat[feat["week"] == last], "trained_until": last}, path)
    serve._state.clear(); serve._state["bundle"] = joblib.load(path)
    return TestClient(serve.app), feat[feat["week"] == last]


def test_health(client):
    c, _ = client
    r = c.get("/health")
    assert r.status_code == 200 and r.json()["champion"] == "moving_average_4w"


def test_predict_uses_champion(client):
    c, nxt = client
    code = nxt["stock_code"].iat[0]
    r = c.post("/predict", json={"instances": [{"stock_code": code}, {"stock_code": "NOPE"}]})
    p = r.json()["predictions"]
    assert p[0]["method"] == "moving_average_4w"
    assert p[0]["forecast_units"] == pytest.approx(round(float(nxt["roll_mean_4"].iat[0]), 1))
    assert p[0]["p10"] <= p[0]["p90"]
    assert p[0]["order_quantity"] >= 0
    assert p[1]["error"] == "unknown product"
