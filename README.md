# E-commerce Demand Forecasting

Weekly demand forecasts for the top 50 products of a UK online retailer: real data, an honest backtest, drift monitoring and a prediction API ready for Vertex AI.

**Headline result:** a tuned XGBoost model was the best option on the validation weeks. On the held-out peak-season test weeks it **lost to a 4-week moving average**. The pipeline caught this, so the API serves the moving average, and XGBoost stays as a challenger.

![Test weeks](reports/real/02_backtest.png)

## Results (real data, 12 held-out weeks, Sep–Nov 2011)

| Method | WAPE | MASE | Bias | Est. inventory cost / week |
|---|---|---|---|---|
| **4-week moving average** (champion) | **48.6%** | 0.95 | −15% | **£5,620** |
| XGBoost + MA4 ensemble | 48.7% | 0.95 | −22% | £5,959 |
| XGBoost (log target, chosen on validation) | 51.6% | 1.01 | −28% | £6,558 |
| Naive (last week) | 59.2% | 1.16 | −6% | £6,019 |
| Seasonal naive (same week last year) | 75.4% | 1.48 | +13% | £5,995 |

- The XGBoost p10–p90 interval covered **79%** of actuals (target 80%).
- XGBoost under-forecasts the Q4 ramp-up (bias −28%). Shipping it would have cost an estimated **17% more** per week than the champion.
- **Drift:** PSI flagged the lag and rolling-demand features as demand climbed into Q4, plus `zero_share_13` (PSI 0.90). Calendar features drift by design.
- **Accuracy alert:** did not fire. Recent WAPE was 50.3% vs a 50.8% backtest average.

Full write-up: [`reports/real/results_memo.md`](reports/real/results_memo.md).

## Data

**Source:** [UCI Online Retail II](https://archive.ics.uci.edu/dataset/502/online+retail+ii): 1,067,371 order lines, Dec 2009–Dec 2011. Check the UCI page for licence terms. The data is not committed to this repo; download it into `data/`.

**Cleaning:** 6.01% of rows removed:

| Removed | Rows |
|---|---|
| Cancelled invoices | 19,494 |
| Non-positive quantity | 3,457 |
| Non-positive price | 2,750 |
| Postage, fee and adjustment codes | 4,793 |
| Exact duplicates | 33,663 |

## Method

1. **Weekly panel:** top 50 products by revenue, with weeks that had no sales filled with zero. Partial weeks at the start and end are dropped.
2. **Features:** lags 1–52, rolling mean/std/max, expanding level, weeks-to-Christmas, Q4 flag, log price and zero-share. Everything is built from `shift(1)`, so a week never sees its own sales, and tests check this.
3. **Global XGBoost:** one model across all products, plus quantile models for p10 and p90.
4. **Model selection:** the target transform (Tweedie, log, scaled-by-level) was chosen on a validation window (weeks −24 to −13). The test window (last 12 weeks) was then scored once.
5. **Rolling-origin backtest:** retrained every week on data before the forecast week, and compared against three baselines.
6. **Cost model:** lost margin of 35% of price per unit short, holding/markdown of 5% per unit left over. These rates are assumptions.
7. **Serving:** the API serves whichever method won the held-out test (`champion` in the artifact).

## Run

```bash
pip install -e ".[dev]"
python -m edf.run --data data/online_retail_II.xlsx   # or: python -m edf.run --demo
pytest -q                                              # 11 tests
uvicorn edf.serve:app --port 8080
curl -X POST localhost:8080/predict -H 'content-type: application/json' \
     -d '{"instances":[{"stock_code":"85123A"}]}'
```

## Deploy to Vertex AI

The container uses Vertex AI's custom-container contract (`AIP_HTTP_PORT`, `AIP_HEALTH_ROUTE`, `AIP_PREDICT_ROUTE`, and `{"instances": [...]}` in, `{"predictions": [...]}` out).

```bash
PROJECT=my-gcp-project REGION=europe-west2 ./deploy/deploy_vertex.sh
```

Undeploy the endpoint afterwards to stop billing.

## Limitations and next steps

- Only one full seasonal cycle before the test window, so `lag_52` is weak.
- Next steps: price-change and promotion features, a Q4 ramp feature, and direct multi-horizon models for supplier lead times.
- Long-tail items need an intermittent-demand method (Croston/TSB).
- Cost rates are illustrative, not the retailer's margins.
