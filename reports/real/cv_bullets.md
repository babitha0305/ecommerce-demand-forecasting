# CV bullets (generated from the real results — verify before use)

- Built a weekly demand-forecasting pipeline for the top 50 products of a UK online retailer (UCI Online Retail II, 1.07M order lines), removing cancellations, returns, fee codes and duplicates (6.01% of rows) and engineering leak-free lag, rolling and seasonal features.
- Prevented a costly deployment: a validation-selected XGBoost model scored 51.6% WAPE on 12 held-out peak-season weeks vs 48.6% for a moving average 4w baseline (+17% estimated inventory cost), so the baseline was kept as champion and the model's -28% under-forecast bias was diagnosed.
- Packaged forecasts with p10/p90 intervals behind a FastAPI service using Vertex AI custom-container routes, with PSI drift checks, an accuracy alert and pytest tests.
