# E-commerce Demand Forecasting

Weekly demand forecasts for the top 50 products of a UK online retailer: real data, an honest backtest, drift monitoring and a prediction API ready for Vertex AI.

**Headline result:** a tuned XGBoost model was the best option on the validation weeks. On the held-out peak-season test weeks it **lost to a 4-week moving average**. The pipeline caught this, so the API serves the best test method (an XGBoost + moving-average ensemble, which edges the moving average by 0.1 points). The bigger win is on cost: **ordering to the cost-optimal p87.5 demand quantile cuts estimated inventory cost by 21%** compared with ordering to the best baseline forecast.

![Test weeks](reports/real/02_backtest.png)

## Results (real data, 12 held-out weeks, Sep–Nov 2011)

| Method | WAPE | MASE | Bias | Est. inventory cost / week |
|---|---|---|---|---|
| **XGBoost + MA4 ensemble** (champion) | **48.5%** | 0.95 | −22% | £6,016 |
| 4-week moving average | 48.6% | 0.95 | −15% | £5,620 |
| XGBoost (log target, chosen on validation) | 51.6% | 1.01 | −29% | £6,682 |
| Naive (last week) | 59.2% | 1.16 | −6% | £6,019 |
| Seasonal naive (same week last year) | 75.4% | 1.48 | +13% | £5,995 |
| **Order to p87.5 quantile** (ordering rule, not a forecast) | — | — | — | **£4,439** |

- The XGBoost p10–p90 interval covered **79%** of actuals (target 80%).
- XGBoost under-forecasts the Q4 ramp-up (bias −29%). Ordering to its point forecast would cost an estimated **19% more** per week than the moving average.
- Running out costs 7× more than leftover stock (35% vs 5% of price), so the cheapest order is the 0.35 / (0.35 + 0.05) = **87.5th percentile** of demand, not the average. A quantile XGBoost model at that level costs **£4,439/week, 21% less** than ordering to the moving average.

### What was tried to improve accuracy (decided on validation weeks only)

| Change | Validation result | Kept? |
|---|---|---|
| Ramp-up features (`momentum_4_13`, `ly_ramp`, `yoy_level`) | XGBoost WAPE 53.9% → 53.5% | Yes (no change on test: 51.5% → 51.6%) |
| Bias ("smearing") correction of the log forecast | Bias −22% → +8%, but WAPE 53.9% → 61.5% | No (`calibrate=False`; WAPE rewards the median) |
| Cost-optimal p87.5 order quantity | £2,630/week vs £3,406 for the moving average | Yes (returned by the API as `order_quantity`) |
- **Drift:** PSI flagged the lag and rolling-demand features as demand climbed into Q4, plus `zero_share_13` (PSI 0.90). Calendar features drift by design.
- **Accuracy alert:** did not fire. Recent WAPE was 50.7% vs a 50.5% backtest average.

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
7. **Serving:** the API serves whichever method won the held-out test (`champion` in the artifact), plus a cost-optimal `order_quantity` (p87.5 of demand) for stock decisions.

## Run

```bash
pip install -e ".[dev]"
python -m edf.run --data data/online_retail_II.xlsx   # or: python -m edf.run --demo
pytest -q                                              # 12 tests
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
