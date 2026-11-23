# Weekly demand forecasting — results memo

**Data:** UCI Online Retail II (UK online gift retailer). 1,067,371 order lines → 1,003,214 after cleaning (6.01% removed: cancellations, returns, zero prices, postage/fee codes, duplicates).
**Scope:** top 50 products by revenue, 104 weeks (2009-12-07 to 2011-11-28).
**Protocol:** target transform chosen on a validation window (validation WAPE: tweedie 57.5%, log 53.5%, scaled 60.4% → **log**), then scored once on the last 12 weeks with a weekly-retrained rolling origin that never sees the forecast week.

## Accuracy (1-week-ahead, test weeks)
| Method | WAPE | MAE (units) | MASE | Bias |
|---|---|---|---|---|
| ensemble | 48.5% | 176.9 | 0.95 | -22.2% |
| moving_average_4w | 48.6% | 177.2 | 0.95 | -15.0% |
| xgboost | 51.6% | 188.1 | 1.01 | -29.4% |
| naive | 59.2% | 215.9 | 1.16 | -6.3% |
| seasonal_naive | 75.4% | 275.0 | 1.48 | +13.2% |

XGBoost was the best model on the validation weeks, but on the untouched test weeks it is **6% worse** than moving_average_4w (51.6% vs 48.6% WAPE) and would cost **19% more** per week. It under-forecasts the Q4 ramp-up (bias -29%).
The XGBoost 10–90% interval contained the actual **79%** of the time (target 80%).

## Business impact (assumption-based)
Ordering to the forecast; lost margin = 35% of price per unit short, holding/markdown = 5% per unit left over.
`order_qty` orders to the p87.5 demand quantile instead, the cost-optimal level for those rates
(0.35 / (0.35 + 0.05)); it is 21% cheaper than ordering to the moving average 4w forecast.
| Method | Cost / week |
|---|---|
| order_qty | £4,439 |
| moving_average_4w | £5,620 |
| seasonal_naive | £5,995 |
| ensemble | £6,016 |
| naive | £6,019 |
| xgboost | £6,682 |

## Decision
Do not ship XGBoost. Champion on test: **ensemble**. Keep XGBoost as a challenger and re-evaluate after adding promotion/price-change and Q4 ramp features.

## Monitoring
Features with drift (PSI ≥ 0.1) in the last 8 weeks: weeks_to_christmas, week_of_year, month, zero_share_13, yoy_level, lag_52, lag_1, lag_4, lag_2, lag_3, lag_8, momentum_4_13, roll_max_4, roll_std_4, level_expanding, roll_mean_4, lag_13, roll_mean_13, ly_ramp (calendar features drift by design around Q4).
Accuracy alert: recent WAPE 50.7% vs backtest average 50.5% → alert = False.

## Limitations
- Top 50 products only; long-tail items need an intermittent-demand method (Croston/TSB).
- 2 years of history = one full seasonal cycle before the test window, so lag_52 is weak.
- Cost rates are assumptions, not the retailer's margins. 1-week horizon only.
