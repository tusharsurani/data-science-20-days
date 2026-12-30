# Day 8: Daily Demand Forecasting (UCI Bike Sharing)

## Problem
Forecast total daily bike rentals (`cnt`) for the next 7 days. The question is whether a statistical model or gradient boosting beats a seasonal-naive baseline when evaluated honestly, with rolling-origin backtests that never see the future.

## Dataset
UCI Bike Sharing (Capital Bikeshare, Washington DC), `day.csv`: 731 days, 2011-01-01 to 2012-12-31. Source: https://archive.ics.uci.edu/dataset/275/bike+sharing+dataset. Licence: CC BY 4.0. Downloaded at runtime into `data/` (git-ignored).

## Approach
- **Backtest:** expanding window, first forecast origin after 364 days of history (2011-12-31), then one origin every 14 days: 26 origins, each forecasting days +1 to +7 (182 forecasts per model). Each model is refit at every origin on data up to that origin only.
- **Seasonal naive** (baseline): repeat the last observed week.
- **ETS:** Holt-Winters (statsmodels) on log counts, damped additive trend, additive weekly season.
- **Gradient boosting:** `HistGradientBoostingRegressor`, one direct model across horizons. Features: horizon, weekday, holiday, working day (calendar facts known in advance), last value, 7- and 28-day mean (log), same-weekday counts 1 and 2 weeks before the target, day-of-year sin/cos. Training rows come only from origins whose 7-day targets end on or before the current origin.
- **No weather features:** the weather of future days is not known at forecast time, so it is excluded rather than leaked.
- **Leakage checks** (`tests/test_forecast.py`): features and GBM forecasts are unchanged when all values after the origin are altered.

## Results
Pooled over all 182 backtest forecasts (counts are rentals/day; mean daily demand in the data is about 4,500):

| Model | MAE | RMSE | MAPE % | WAPE % | Beats naive on 7-day MAE at |
|---|---|---|---|---|---|
| Seasonal naive | 1088.5 | 1481.9 | 26.4 | 19.3 | n/a |
| ETS (log, damped) | **907.5** | **1222.2** | **21.8** | **16.1** | 81% of origins |
| Gradient boosting | 1033.8 | 1332.0 | 22.8 | 18.3 | 62% of origins |

ETS is best on every metric: about 17% lower MAE than the baseline. Gradient boosting is only about 5% better than the baseline in MAE and is worse than ETS. With ~26 origins and a single dataset these gaps are indicative, not statistically tested.

![backtest](results/backtest.png)

Numbers come from `results/metrics.json` (written by `python src/main.py`); per-forecast predictions are in `results/backtest_predictions.csv`.

## How to run
```
pip install -r requirements.txt
python src/main.py     # about 20 s on 2 CPU cores; needs internet once to download the data
pytest                 # offline, a few seconds, synthetic fixtures
```

## Limitations
- Only two years of data, with strong growth from 2011 to 2012 and a mid-2012 dip. The first backtest year is the only history the models have, so early origins have just one season to learn from. Yearly seasonality cannot be validated well.
- Origins are 14 days apart, so each origin lands on the same weekday. The per-horizon MAE in `metrics.json` therefore mixes horizon with weekday and is not a clean horizon curve; I do not interpret it.
- Little tuning was done (no hyperparameter search for GBM or ETS); a tuned GBM could change the ranking. GBM trains on few rows early on, which probably hurts it.
- Daily totals only; no prediction intervals. MAPE is inflated by low-demand winter days.
- Test fixtures are simulated (synthetic series), used only to check logic, not for any reported number.
