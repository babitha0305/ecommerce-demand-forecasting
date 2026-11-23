import numpy as np
import pandas as pd
import pytest

from edf import data, evaluate, features, monitor
from edf.models import BASELINES, DemandModel


@pytest.fixture(scope="module")
def feat():
    tx, _ = data.clean(data.demo_transactions().rename(columns=data.COLS))
    return features.make_features(data.weekly_demand(tx, top_n=8))


def test_clean_removes_bad_rows():
    raw = pd.DataFrame({
        "invoice": ["1", "C2", "3", "4", "5", "1"],
        "stock_code": ["85123A", "85123A", "POST", "22423", "22423", "85123A"],
        "description": ["a"] * 6,
        "quantity": [5, -5, 1, 0, 2, 5],
        "invoice_date": pd.to_datetime(["2010-01-04"] * 6),
        "price": [2.5, 2.5, 18.0, 3.0, 0.0, 2.5],
        "customer_id": [1.0] * 6, "country": ["UK"] * 6,
    })
    tx, log = data.clean(raw)
    assert len(tx) == 1 and log["rows_in"] == 6
    assert tx["revenue"].iat[0] == pytest.approx(12.5)


def test_weekly_demand_zero_fills(feat):
    per_item = feat.groupby("stock_code")["week"].nunique()
    assert per_item.nunique() == 1  # every product has every week


def test_features_have_no_leakage(feat):
    f = feat.sort_values(["stock_code", "week"]).reset_index(drop=True)
    g = f.groupby("stock_code")["units"]
    m = f["lag_1"].notna()
    assert np.allclose(f.loc[m, "lag_1"], g.shift(1)[m])
    # the current week's sales must never appear in its own features
    m4 = f["roll_mean_4"].notna()
    exp = g.transform(lambda s: s.shift(1).rolling(4).mean())
    both = m4 & exp.notna()
    assert np.allclose(f.loc[both, "roll_mean_4"], exp[both])
    # last year's ramp uses only weeks t-56..t-52
    ly = (g.shift(52) + 1) / (g.transform(lambda s: s.shift(53).rolling(4, min_periods=1).mean()) + 1)
    m52 = f["ly_ramp"].notna() & ly.notna()
    assert m52.any() and np.allclose(f.loc[m52, "ly_ramp"], ly[m52])


def test_metrics():
    y, p = np.array([10, 0, 5.0]), np.array([8, 1, 5.0])
    assert evaluate.wape(y, p) == pytest.approx(3 / 15)
    assert evaluate.bias(y, p) == pytest.approx(-1 / 15)
    assert evaluate.coverage(y, y - 1, y + 1) == 1.0


@pytest.mark.parametrize("target", ["log", "tweedie", "scaled"])
def test_model_outputs_ordered_and_non_negative(feat, target):
    tr = feat.dropna(subset=["lag_1"])
    m = DemandModel(target=target, params={**DemandModel().params, "n_estimators": 30}).fit(tr)
    pr = m.predict(tr.tail(40))
    assert (pr["p10"] >= 0).all() and (pr["p10"] <= pr["forecast"]).all() and (pr["forecast"] <= pr["p90"]).all()
    assert (pr["order_qty"] >= 0).all() and (pr["order_qty"] <= pr["p90"]).all()


def test_calibration_removes_in_sample_bias(feat):
    tr = feat.dropna(subset=["lag_1"])
    m = DemandModel(target="log", calibrate=True, params={**DemandModel().params, "n_estimators": 30}).fit(tr)
    assert m.predict(tr)["forecast"].sum() == pytest.approx(tr["units"].sum(), rel=0.01)


def test_backtest_trains_only_on_past(feat):
    bt = evaluate.backtest(feat, n_origins=2, min_train_weeks=40, target="log")
    assert bt["week"].nunique() == 2
    assert {"xgboost", "ensemble", *BASELINES} <= set(bt.columns)


def test_psi_detects_shift():
    rng = np.random.default_rng(0)
    a = rng.normal(0, 1, 2000)
    assert monitor.psi(a, rng.normal(0, 1, 2000)) < 0.1
    assert monitor.psi(a, rng.normal(2, 1, 2000)) > 0.25
