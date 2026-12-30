# Interview questions

1. How does the backtest guarantee that no future information reaches a forecast, and which tests check it? (`src/forecast.py`, `rolling_origin_backtest`, `gbm_forecast`; `tests/test_forecast.py`)
2. Why were weather columns excluded from the features, and what would change if forecast weather were available? (`src/forecast.py`, `_features`; `README.md`, Approach)
3. Why does the GBM use lagged values at `target - 7` and `target - 14`, and what limits the forecast horizon to 7 days? (`src/forecast.py`, `_features`, `HORIZON`)
4. Why is ETS fit on log counts, and how does that affect the error metrics compared with fitting on raw counts? (`src/forecast.py`, `ets_forecast`; `src/main.py`)
5. Why is the per-horizon MAE in the results not a reliable horizon curve, and how would you fix the backtest design? (`src/main.py`, `STEP`; `results/metrics.json`, `mae_by_horizon`)

## Extension exercises
1. Add a seasonal-naive variant that averages the last four same weekdays and a ridge or SARIMAX model, then compare them using paired per-origin errors.
2. Use a step that is not a multiple of 7 (for example 10 days) and add prediction intervals (quantile GBM or ETS simulation); report their coverage.
