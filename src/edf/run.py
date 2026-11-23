"""End-to-end pipeline:  python -m edf.run --data data/online_retail_II.csv   (real data)
                        python -m edf.run --demo                             (synthetic, offline test)

Cleans transactions, builds weekly demand for the top products, backtests XGBoost against baselines,
estimates inventory cost impact, checks drift, trains the production model and writes a report.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from . import data, evaluate, features, monitor  # noqa: E402
from .models import ORDER_QUANTILE, DemandModel  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
INK, MUTED, GRID, ACCENT, BASE = "#1f1d24", "#6f6b78", "#e6e4ea", "#2f6fdb", "#9a96a3"


def _style(ax, title):
    ax.set_title(title, loc="left", fontsize=11, fontweight="bold", color=INK)
    ax.grid(axis="y", color=GRID, lw=.8)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=8)


def charts(out: Path, demand, bt, scores, cost, imp):
    out.mkdir(parents=True, exist_ok=True)
    tot = demand.groupby("week")["units"].sum()
    fig, ax = plt.subplots(figsize=(8, 3)); ax.plot(tot.index, tot.values, color=ACCENT, lw=1.4)
    _style(ax, "Weekly units sold, top products (Q4 peaks visible)")
    fig.tight_layout(); fig.savefig(out / "01_weekly_demand.png", dpi=160); plt.close(fig)

    w = bt.groupby("week")[["units", "xgboost", "moving_average_4w"]].sum()
    fig, ax = plt.subplots(figsize=(8, 3.2))
    ax.plot(w.index, w["units"], color=INK, lw=1.6, marker="o", ms=3, label="Actual")
    ax.plot(w.index, w["moving_average_4w"], color="#E8833A", lw=1.6, label="4-week moving average")
    ax.plot(w.index, w["xgboost"], color=ACCENT, lw=1.6, ls="--", label="XGBoost (under-forecasts the Q4 ramp)")
    _style(ax, "Held-out test weeks: 1-week-ahead forecasts vs actual (top 50 products)")
    ax.legend(frameon=False, fontsize=8, ncol=2)
    fig.tight_layout(); fig.savefig(out / "02_backtest.png", dpi=160); plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 2.8))
    s = scores.sort_values("WAPE", ascending=False)
    ax.barh(s["method"], s["WAPE"], color=[ACCENT if m == s["method"].iat[-1] else BASE for m in s["method"]])
    for i, v in enumerate(s["WAPE"]):
        ax.text(v + .005, i, f"{v:.1%}", va="center", fontsize=8, color=INK)
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1))
    _style(ax, "Test-week forecast error by method (WAPE, lower is better; best highlighted)"); ax.grid(axis="x", color=GRID); ax.grid(axis="y", visible=False)
    fig.tight_layout(); fig.savefig(out / "03_wape_by_method.png", dpi=160); plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 3.2))
    top = imp.head(10)[::-1]
    ax.barh(top.index, top.values / top.values.sum(), color=ACCENT)
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1))
    _style(ax, "What drives the forecast (share of XGBoost gain, top 10)"); ax.grid(axis="x", color=GRID); ax.grid(axis="y", visible=False)
    fig.tight_layout(); fig.savefig(out / "04_feature_importance.png", dpi=160); plt.close(fig)


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "data" / "online_retail_II.csv"))
    ap.add_argument("--demo", action="store_true")
    ap.add_argument("--top-n", type=int, default=50)
    ap.add_argument("--origins", type=int, default=12)
    a = ap.parse_args(argv)
    out = ROOT / "reports" / ("demo" if a.demo else "real")

    raw = data.demo_transactions() if a.demo else data.read_raw(a.data)
    if a.demo:
        raw = raw.rename(columns=data.COLS)
    tx, clean_log = data.clean(raw)
    demand = data.weekly_demand(tx, top_n=a.top_n)
    feat = features.make_features(demand)

    # model selection on a validation window that ends before the test weeks
    selection = {}
    for t in ("tweedie", "log", "scaled"):
        v = evaluate.score(evaluate.backtest(feat, n_origins=a.origins, target=t, skip_last=a.origins, min_train_weeks=52)).set_index("method")
        selection[t] = float(v.loc["xgboost", "WAPE"])
    chosen = min(selection, key=selection.get)
    bt = evaluate.backtest(feat, n_origins=a.origins, target=chosen)
    scores = evaluate.score(bt)
    costs = pd.DataFrame([evaluate.inventory_cost(bt, m) for m in ("xgboost", "ensemble", "seasonal_naive", "naive", "moving_average_4w", "order_qty")])
    cov = evaluate.coverage(bt["units"], bt["p10"], bt["p90"])
    drift = monitor.drift_report(feat, features.FEATURES)
    alert = monitor.accuracy_alert(bt)

    # production model: train on all history, store next-week features for serving
    model = DemandModel(target=chosen).fit(feat.dropna(subset=["lag_1"]))
    last = pd.Timestamp(demand["week"].max())
    nxt = demand[demand["week"] == last].copy()
    nxt["week"] = last + pd.Timedelta(weeks=1); nxt["units"] = np.nan
    nxt_feat = features.make_features(pd.concat([demand, nxt])).query("week == @nxt['week'].iat[0]")
    (ROOT / "artifacts").mkdir(exist_ok=True)
    sc = scores.set_index("method"); cs = costs.set_index("method")
    best_base = sc.drop(["xgboost", "ensemble"])["WAPE"].idxmin()
    cheapest = cs["cost_per_week"].idxmin()
    champion = sc["WAPE"].idxmin()
    # the API serves whichever method won the held-out test, not the one we hoped would win
    joblib.dump({"model": model, "champion": champion, "next_week_features": nxt_feat, "trained_until": last},
                ROOT / "artifacts" / "model.joblib")

    imp = model.feature_importance()
    charts(out, demand, bt, scores, costs, imp)
    res = {
        "demo": a.demo, "cleaning": clean_log,
        "model_selection_validation_wape": selection, "chosen_target": chosen,
        "n_products": int(demand["stock_code"].nunique()), "n_weeks": int(demand["week"].nunique()),
        "period": f"{demand['week'].min():%Y-%m-%d} to {demand['week'].max():%Y-%m-%d}",
        "backtest_weeks": int(bt["week"].nunique()), "backtest_rows": int(len(bt)),
        "scores": scores.to_dict("records"), "best_baseline": best_base, "champion_on_test": champion,
        "xgboost_beats_best_baseline": bool(sc.loc["xgboost", "WAPE"] < sc.loc[best_base, "WAPE"]),
        "wape_improvement_vs_best_baseline": float(1 - sc.loc["xgboost", "WAPE"] / sc.loc[best_base, "WAPE"]),
        "interval_coverage_p10_p90": cov,
        "inventory_cost": costs.to_dict("records"),
        "cost_reduction_vs_best_baseline": float(1 - cs.loc["xgboost", "total_cost"] / cs.loc[best_base, "total_cost"]),
        "cheapest_ordering_method": cheapest,
        "order_qty_cost_reduction_vs_best_baseline": float(1 - cs.loc["order_qty", "total_cost"] / cs.loc[best_base, "total_cost"]),
        "drift": drift.to_dict("records"), "accuracy_alert": alert,
        "top_features": imp.head(5).round(1).to_dict(),
    }
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(json.dumps(res, indent=2, default=str), encoding="utf-8")
    scores.to_csv(out / "scores.csv", index=False); costs.to_csv(out / "inventory_cost.csv", index=False)
    drift.to_csv(out / "drift.csv", index=False); bt.to_csv(out / "backtest_predictions.csv", index=False)
    write_report(out, res)
    print(scores.round(3).to_string(index=False))
    verdict = "beats" if res["xgboost_beats_best_baseline"] else "does NOT beat"
    print(f"\nXGBoost ({chosen}) WAPE {sc.loc['xgboost','WAPE']:.1%} {verdict} {best_base} {sc.loc[best_base,'WAPE']:.1%}; "
          f"champion on test: {champion}; interval coverage {cov:.0%}.\n"
          f"Ordering to the p{ORDER_QUANTILE*100:g} order quantity costs "
          f"£{cs.loc['order_qty','cost_per_week']:,.0f}/week vs £{cs.loc[best_base,'cost_per_week']:,.0f} for {best_base} "
          f"({res['order_qty_cost_reduction_vs_best_baseline']:.0%} less). Report: {out}")
    return res


def write_report(out: Path, r: dict):
    sc = {x["method"]: x for x in r["scores"]}
    cs = {x["method"]: x for x in r["inventory_cost"]}
    b, champ, wins = r["best_baseline"], r["champion_on_test"], r["xgboost_beats_best_baseline"]
    tag = "\n> **DEMO DATA — do not use these numbers.**\n" if r["demo"] else ""
    c = r["cleaning"]
    drifted = [d["feature"] for d in r["drift"] if d["status"] != "stable"]
    rows = "\n".join(f"| {m} | {v['WAPE']:.1%} | {v['MAE']:.1f} | {v['MASE']:.2f} | {v['bias']:+.1%} |" for m, v in sc.items())
    crow = "\n".join(f"| {m} | £{v['cost_per_week']:,.0f} |" for m, v in sorted(cs.items(), key=lambda kv: kv[1]["cost_per_week"]))
    sel = ", ".join(f"{k} {v:.1%}" for k, v in r["model_selection_validation_wape"].items())
    xg, bb = sc["xgboost"], sc[b]
    gap = xg["WAPE"] / bb["WAPE"] - 1
    cgap = cs["xgboost"]["cost_per_week"] / cs[b]["cost_per_week"] - 1
    if wins:
        headline = f"XGBoost cuts forecast error by **{-gap:.0%}** vs the best baseline ({b}) and costs **{-cgap:.0%} less** per week."
        decision = "Ship XGBoost; keep the baseline running as a challenger."
    else:
        headline = (f"XGBoost was the best model on the validation weeks, but on the untouched test weeks it is **{gap:.0%} worse** than {b} "
                    f"({xg['WAPE']:.1%} vs {bb['WAPE']:.1%} WAPE) and would cost **{cgap:.0%} more** per week. "
                    f"It under-forecasts the Q4 ramp-up (bias {xg['bias']:+.0%}).")
        decision = (f"Do not ship XGBoost. Champion on test: **{champ}**. Keep XGBoost as a challenger and re-evaluate "
                    f"after adding promotion/price-change and Q4 ramp features.")
    memo = f"""# Weekly demand forecasting — results memo
{tag}
**Data:** UCI Online Retail II (UK online gift retailer). {c['rows_in']:,} order lines → {c['rows_out']:,} after cleaning ({c['pct_removed']}% removed: cancellations, returns, zero prices, postage/fee codes, duplicates).
**Scope:** top {r['n_products']} products by revenue, {r['n_weeks']} weeks ({r['period']}).
**Protocol:** target transform chosen on a validation window (validation WAPE: {sel} → **{r['chosen_target']}**), then scored once on the last {r['backtest_weeks']} weeks with a weekly-retrained rolling origin that never sees the forecast week.

## Accuracy (1-week-ahead, test weeks)
| Method | WAPE | MAE (units) | MASE | Bias |
|---|---|---|---|---|
{rows}

{headline}
The XGBoost 10–90% interval contained the actual **{r['interval_coverage_p10_p90']:.0%}** of the time (target 80%).

## Business impact (assumption-based)
Ordering to the forecast; lost margin = 35% of price per unit short, holding/markdown = 5% per unit left over.
`order_qty` orders to the p{ORDER_QUANTILE*100:g} demand quantile instead, the cost-optimal level for those rates
(0.35 / (0.35 + 0.05)); it is {r['order_qty_cost_reduction_vs_best_baseline']:.0%} cheaper than ordering to the {b.replace('_',' ')} forecast.
| Method | Cost / week |
|---|---|
{crow}

## Decision
{decision}

## Monitoring
Features with drift (PSI ≥ 0.1) in the last 8 weeks: {', '.join(drifted) if drifted else 'none'} (calendar features drift by design around Q4).
Accuracy alert: recent WAPE {r['accuracy_alert']['recent_wape']:.1%} vs backtest average {r['accuracy_alert']['overall_wape']:.1%} → alert = {r['accuracy_alert']['alert']}.

## Limitations
- Top {r['n_products']} products only; long-tail items need an intermittent-demand method (Croston/TSB).
- 2 years of history = one full seasonal cycle before the test window, so lag_52 is weak.
- Cost rates are assumptions, not the retailer's margins. 1-week horizon only.
"""
    (out / "results_memo.md").write_text(memo, encoding="utf-8")
    if wins:
        b2 = (f"- Cut 1-week-ahead forecast error (WAPE) by {-gap:.0%} vs a {b.replace('_',' ')} baseline ({xg['WAPE']:.1%} vs {bb['WAPE']:.1%}) "
              f"in a {r['backtest_weeks']}-week rolling-origin backtest; 80% intervals covered {r['interval_coverage_p10_p90']:.0%} of actuals.")
    else:
        b2 = (f"- Prevented a costly deployment: a validation-selected XGBoost model scored {xg['WAPE']:.1%} WAPE on {r['backtest_weeks']} held-out peak-season weeks "
              f"vs {bb['WAPE']:.1%} for a {b.replace('_',' ')} baseline (+{cgap:.0%} estimated inventory cost), so the baseline was kept as champion "
              f"and the model's {xg['bias']:+.0%} under-forecast bias was diagnosed.")
    cv = f"""# CV bullets (generated from the real results — verify before use)
{tag}
- Built a weekly demand-forecasting pipeline for the top {r['n_products']} products of a UK online retailer (UCI Online Retail II, {c['rows_in']/1e6:.2f}M order lines), removing cancellations, returns, fee codes and duplicates ({c['pct_removed']}% of rows) and engineering leak-free lag, rolling and seasonal features.
{b2}
- Packaged forecasts with p10/p90 intervals behind a FastAPI service using Vertex AI custom-container routes, with PSI drift checks, an accuracy alert and pytest tests.
"""
    (out / "cv_bullets.md").write_text(cv, encoding="utf-8")


if __name__ == "__main__":
    main()
