"""Baselines and a global XGBoost model with quantile prediction intervals."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import xgboost as xgb

from .features import FEATURES, SCALED_FEATURES

QUANTILES = (0.1, 0.9)


def naive(df: pd.DataFrame) -> pd.Series:
    """Last week's sales."""
    return df["lag_1"].fillna(0.0)


def seasonal_naive(df: pd.DataFrame) -> pd.Series:
    """Sales in the same week last year, falling back to last week when a year of history is missing."""
    return df["lag_52"].fillna(df["lag_1"]).fillna(0.0)


def moving_average(df: pd.DataFrame) -> pd.Series:
    """Mean of the last 4 weeks."""
    return df["roll_mean_4"].fillna(0.0)


BASELINES = {"naive": naive, "seasonal_naive": seasonal_naive, "moving_average_4w": moving_average}


@dataclass
class DemandModel:
    """Global XGBoost demand model with 10%/90% quantile models.

    target:
      "tweedie" - raw units, Tweedie objective (intermittent, non-negative demand)
      "log"     - log1p(units), squared error; damps one-off bulk orders
      "scaled"  - units / (13-week level + 1); scale-free across products, so one model fits
                  fast and slow sellers alike (forecast is rescaled back to units)
    """
    target: str = "log"  # chosen on a validation window (weeks -24..-13), before scoring the test weeks
    params: dict = field(default_factory=lambda: dict(n_estimators=300, learning_rate=0.05, max_depth=4,
                                                     subsample=0.8, colsample_bytree=0.8, min_child_weight=10,
                                                     reg_lambda=5.0, random_state=42, n_jobs=4))
    point: xgb.XGBRegressor | None = None
    lower: xgb.XGBRegressor | None = None
    upper: xgb.XGBRegressor | None = None

    def _cols(self):
        return FEATURES + (SCALED_FEATURES if self.target == "scaled" else [])

    @staticmethod
    def _level(df):
        return df["roll_mean_13"].fillna(0.0) + 1.0

    def _y(self, df):
        if self.target == "log":
            return np.log1p(df["units"])
        if self.target == "scaled":
            return (df["units"] / self._level(df)).clip(upper=10)  # cap extreme one-off orders at 10x level
        return df["units"]

    def _inv(self, v, df):
        if self.target == "log":
            return np.expm1(v)
        if self.target == "scaled":
            return v * self._level(df).values
        return v

    def fit(self, train: pd.DataFrame) -> "DemandModel":
        X, y = train[self._cols()], self._y(train)
        point_obj = dict(objective="reg:tweedie", tweedie_variance_power=1.3) if self.target == "tweedie" else dict(objective="reg:squarederror")
        self.point = xgb.XGBRegressor(**point_obj, **self.params).fit(X, y)
        self.lower = xgb.XGBRegressor(objective="reg:quantileerror", quantile_alpha=QUANTILES[0], **self.params).fit(X, y)
        self.upper = xgb.XGBRegressor(objective="reg:quantileerror", quantile_alpha=QUANTILES[1], **self.params).fit(X, y)
        return self

    def predict(self, df: pd.DataFrame) -> pd.DataFrame:
        X = df[self._cols()]
        p = np.clip(self._inv(self.point.predict(X), df), 0, None)
        lo = np.clip(self._inv(self.lower.predict(X), df), 0, None)
        hi = np.clip(self._inv(self.upper.predict(X), df), 0, None)
        lo, hi = np.minimum(lo, p), np.maximum(hi, p)  # keep intervals ordered around the point forecast
        return pd.DataFrame({"forecast": p, "p10": lo, "p90": hi}, index=df.index)

    def feature_importance(self) -> pd.Series:
        imp = self.point.get_booster().get_score(importance_type="gain")
        return pd.Series(imp).reindex(self._cols()).fillna(0).sort_values(ascending=False)
