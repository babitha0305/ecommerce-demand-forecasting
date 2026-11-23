"""Leak-free features for 1-week-ahead demand forecasting.

Every feature for week t uses only sales from weeks < t (lags start at 1).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

LAGS = [1, 2, 3, 4, 8, 13, 52]
FEATURES = ([f"lag_{l}" for l in LAGS] +
            ["roll_mean_4", "roll_mean_13", "roll_std_4", "roll_max_4", "level_expanding",
             "week_of_year", "month", "weeks_to_christmas", "is_q4", "log_price", "zero_share_13",
             # ramp-up signals: is demand accelerating now, and how did it move at this point last year?
             "momentum_4_13", "ly_ramp", "yoy_level"])
# the same signals relative to each product's 13-week level (scale-free across products)
SCALED_FEATURES = [f"s_lag_{l}" for l in LAGS] + ["s_roll_mean_4", "s_roll_max_4", "s_roll_std_4"]


def _weeks_to_christmas(week: pd.Series) -> pd.Series:
    xmas = pd.to_datetime(week.dt.year.astype(str) + "-12-25")
    d = (xmas - week).dt.days / 7
    return d.where(d >= 0, d + 52.14)


def make_features(demand: pd.DataFrame) -> pd.DataFrame:
    df = demand.sort_values(["stock_code", "week"]).copy()
    g = df.groupby("stock_code")["units"]
    for l in LAGS:
        df[f"lag_{l}"] = g.shift(l)
    shifted = g.shift(1)
    sg = shifted.groupby(df["stock_code"])
    df["roll_mean_4"] = sg.transform(lambda s: s.rolling(4, min_periods=1).mean())
    df["roll_mean_13"] = sg.transform(lambda s: s.rolling(13, min_periods=1).mean())
    df["roll_std_4"] = sg.transform(lambda s: s.rolling(4, min_periods=2).std())
    df["roll_max_4"] = sg.transform(lambda s: s.rolling(4, min_periods=1).max())
    df["level_expanding"] = sg.transform(lambda s: s.expanding().mean())
    df["zero_share_13"] = sg.transform(lambda s: (s == 0).rolling(13, min_periods=1).mean())
    df["week_of_year"] = df["week"].dt.isocalendar().week.astype(int)
    df["month"] = df["week"].dt.month
    df["weeks_to_christmas"] = _weeks_to_christmas(df["week"])
    df["is_q4"] = (df["month"] >= 10).astype(int)
    df["log_price"] = np.log(df["avg_price"].clip(lower=0.01))
    # +1 keeps the ratios finite for zero-sales weeks; all inputs are already shifted, so no leakage
    df["momentum_4_13"] = (df["roll_mean_4"] + 1) / (df["roll_mean_13"] + 1)
    ly_prior4 = sg.transform(lambda s: s.shift(52).rolling(4, min_periods=1).mean())  # weeks t-56..t-53
    df["ly_ramp"] = (df["lag_52"] + 1) / (ly_prior4 + 1)  # last year's growth into this week
    ly_level13 = sg.transform(lambda s: s.shift(52).rolling(13, min_periods=1).mean())  # weeks t-65..t-53
    df["yoy_level"] = (df["roll_mean_13"] + 1) / (ly_level13 + 1)  # recent level vs the same weeks last year
    level = df["roll_mean_13"].fillna(0.0) + 1.0
    for l in LAGS:
        df[f"s_lag_{l}"] = df[f"lag_{l}"] / level
    for c in ("roll_mean_4", "roll_max_4", "roll_std_4"):
        df[f"s_{c}"] = df[c] / level
    return df
