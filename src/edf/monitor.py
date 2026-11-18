"""Production monitoring: feature drift (PSI) and accuracy alerts."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .evaluate import wape


def psi(expected, actual, bins: int = 10) -> float:
    """Population Stability Index. <0.1 stable, 0.1-0.25 moderate shift, >0.25 significant shift."""
    e = np.asarray(expected, float); a = np.asarray(actual, float)
    e, a = e[~np.isnan(e)], a[~np.isnan(a)]
    if len(e) == 0 or len(a) == 0:
        return float("nan")
    edges = np.unique(np.quantile(e, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:
        return 0.0
    edges[0], edges[-1] = -np.inf, np.inf
    pe = np.histogram(e, edges)[0] / len(e)
    pa = np.histogram(a, edges)[0] / len(a)
    pe, pa = np.clip(pe, 1e-6, None), np.clip(pa, 1e-6, None)
    return float(np.sum((pa - pe) * np.log(pa / pe)))


def drift_report(feat: pd.DataFrame, features: list[str], recent_weeks: int = 8) -> pd.DataFrame:
    weeks = np.sort(feat["week"].unique())
    cut = weeks[-recent_weeks]
    ref, cur = feat[feat["week"] < cut], feat[feat["week"] >= cut]
    rows = [{"feature": f, "psi": psi(ref[f], cur[f])} for f in features]
    df = pd.DataFrame(rows)
    df["status"] = pd.cut(df["psi"], [-np.inf, 0.1, 0.25, np.inf], labels=["stable", "moderate", "significant"]).astype(str)
    return df.sort_values("psi", ascending=False).reset_index(drop=True)


def accuracy_alert(bt: pd.DataFrame, method: str = "xgboost", window: int = 4, threshold: float = 1.25) -> dict:
    """Alert when recent WAPE is more than `threshold` x the backtest average (model needs retraining)."""
    weekly = bt.groupby("week").apply(lambda g: wape(g["units"], g[method]), include_groups=False)
    recent, overall = float(weekly.tail(window).mean()), float(weekly.mean())
    return {"recent_wape": recent, "overall_wape": overall, "alert": bool(recent > threshold * overall)}
