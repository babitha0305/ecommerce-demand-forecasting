"""Forecast accuracy metrics, rolling-origin backtest and an inventory cost model."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .models import BASELINES, HOLDING_RATE, MARGIN_RATE, DemandModel


def wape(y, f) -> float:
    """Weighted absolute percentage error: sum|error| / sum(actual). Robust to zero-sales weeks."""
    y, f = np.asarray(y, float), np.asarray(f, float)
    return float(np.abs(y - f).sum() / max(np.abs(y).sum(), 1e-9))


def bias(y, f) -> float:
    """Total over-forecast (+) or under-forecast (-) as a share of actual sales."""
    y, f = np.asarray(y, float), np.asarray(f, float)
    return float((f - y).sum() / max(y.sum(), 1e-9))


def mase(y, f, scale: float) -> float:
    """Mean absolute scaled error: MAE divided by the in-sample MAE of the naive forecast."""
    return float(np.mean(np.abs(np.asarray(y, float) - np.asarray(f, float))) / max(scale, 1e-9))


def coverage(y, lo, hi) -> float:
    y = np.asarray(y, float)
    return float(np.mean((y >= np.asarray(lo)) & (y <= np.asarray(hi))))


def naive_scale(train: pd.DataFrame) -> float:
    d = train.dropna(subset=["lag_1"])
    return float(np.mean(np.abs(d["units"] - d["lag_1"])))


def backtest(feat: pd.DataFrame, n_origins: int = 12, min_train_weeks: int = 60, target: str = "log",
             skip_last: int = 0, calibrate: bool = False) -> pd.DataFrame:
    """Rolling origin: for each of the last n weeks, train on all earlier weeks and forecast that week.

    The model never sees the week it is forecasting or anything after it.
    """
    weeks = np.sort(feat["week"].unique())
    if len(weeks) < min_train_weeks + n_origins + skip_last:
        raise ValueError(f"Need at least {min_train_weeks + n_origins + skip_last} weeks of history, have {len(weeks)}")
    rows = []
    origins = weeks[len(weeks) - skip_last - n_origins: len(weeks) - skip_last]
    for origin in origins:
        train = feat[feat["week"] < origin]
        test = feat[feat["week"] == origin]
        model = DemandModel(target=target, calibrate=calibrate).fit(train)
        pred = model.predict(test)
        out = test[["stock_code", "week", "units", "avg_price"]].copy()
        out[["xgboost", "p10", "p90", "order_qty"]] = pred[["forecast", "p10", "p90", "order_qty"]].values
        for name, fn in BASELINES.items():
            out[name] = fn(test).values
        out["ensemble"] = 0.5 * out["xgboost"] + 0.5 * out["moving_average_4w"]
        out["naive_scale"] = naive_scale(train)
        rows.append(out)
    return pd.concat(rows, ignore_index=True)


def score(bt: pd.DataFrame, methods=("xgboost", "ensemble", "seasonal_naive", "naive", "moving_average_4w")) -> pd.DataFrame:
    scale = float(bt["naive_scale"].mean())
    rows = []
    for m in methods:
        rows.append({"method": m, "WAPE": wape(bt["units"], bt[m]), "MAE": float(np.mean(np.abs(bt["units"] - bt[m]))),
                     "MASE": mase(bt["units"], bt[m], scale), "bias": bias(bt["units"], bt[m])})
    return pd.DataFrame(rows).sort_values("WAPE").reset_index(drop=True)


def inventory_cost(bt: pd.DataFrame, method: str, margin_rate: float = MARGIN_RATE, holding_rate: float = HOLDING_RATE) -> dict:
    """Weekly cost of ordering exactly the forecast.

    Under-forecast = lost margin on unmet demand (price x margin_rate per unit).
    Over-forecast  = holding/markdown cost on leftover stock (price x holding_rate per unit).
    The rates are assumptions; change them to match a real business.
    """
    under = np.clip(bt["units"] - bt[method], 0, None)
    over = np.clip(bt[method] - bt["units"], 0, None)
    lost = float((under * bt["avg_price"] * margin_rate).sum())
    hold = float((over * bt["avg_price"] * holding_rate).sum())
    weeks = bt["week"].nunique()
    return {"method": method, "lost_margin": lost, "holding_cost": hold, "total_cost": lost + hold,
            "cost_per_week": (lost + hold) / max(weeks, 1)}
