"""Models and rolling-origin backtest for daily bike demand.

Every forecaster receives only `history` (rows up to and including the forecast
origin) plus calendar columns of the target days (weekday, holiday, working day,
which are known in advance). Weather of the target days is never used.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from statsmodels.tsa.holtwinters import ExponentialSmoothing

HORIZON = 7
CALENDAR = ["weekday", "holiday", "workingday"]


def seasonal_naive(history: pd.DataFrame, horizon: int = HORIZON, season: int = 7) -> np.ndarray:
    """Repeat the last observed week."""
    last = history["cnt"].to_numpy()[-season:]
    return np.array([last[h % season] for h in range(horizon)], dtype=float)


def ets_forecast(history: pd.DataFrame, horizon: int = HORIZON) -> np.ndarray:
    """Holt-Winters on log counts: damped trend, additive weekly season."""
    y = np.log(history["cnt"].to_numpy(dtype=float))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = ExponentialSmoothing(y, trend="add", damped_trend=True, seasonal="add",
                                   seasonal_periods=7, initialization_method="estimated").fit()
    return np.exp(fit.forecast(horizon))


def _features(cnt: np.ndarray, origin: int, h: int, cal: pd.Series) -> dict[str, float]:
    """Features for predicting day origin+h using cnt[:origin+1] only (h in 1..7)."""
    target = origin + h
    lc = np.log(cnt)
    return {
        "h": h,
        "weekday": cal["weekday"], "holiday": cal["holiday"], "workingday": cal["workingday"],
        "last": lc[origin],
        "mean7": lc[origin - 6:origin + 1].mean(),
        "mean28": lc[origin - 27:origin + 1].mean(),
        "same_dow_lag": lc[target - 7],            # target-7 <= origin since h <= 7
        "same_dow_lag2": lc[target - 14],
        "doy_sin": np.sin(2 * np.pi * cal["doy"] / 365.25),
        "doy_cos": np.cos(2 * np.pi * cal["doy"] / 365.25),
    }


def build_table(df: pd.DataFrame, origins: list[int], horizon: int = HORIZON) -> pd.DataFrame:
    """Direct multi-horizon training rows; each row uses data up to its own origin."""
    cnt = df["cnt"].to_numpy(dtype=float)
    doy = pd.to_datetime(df["dteday"]).dt.day_of_year.to_numpy()
    rows = []
    for o in origins:
        for h in range(1, horizon + 1):
            t = o + h
            cal = pd.Series({**{c: df[c].iloc[t] for c in CALENDAR}, "doy": doy[t]})
            row = _features(cnt, o, h, cal)
            row["y"] = np.log(cnt[t])
            row["origin"] = o
            rows.append(row)
    return pd.DataFrame(rows)


def gbm_forecast(df: pd.DataFrame, origin: int, horizon: int = HORIZON, seed: int = 0) -> np.ndarray:
    """Fit on origins whose targets are all <= `origin`, then forecast origin+1..origin+horizon.

    `df` rows beyond `origin` are read only for calendar columns of target days.
    """
    train_origins = list(range(28, origin - horizon + 1))
    train = build_table(df, train_origins, horizon)
    feats = [c for c in train.columns if c not in ("y", "origin")]
    model = HistGradientBoostingRegressor(max_iter=200, learning_rate=0.05, max_depth=4,
                                          random_state=seed)
    model.fit(train[feats], train["y"])
    test = build_table(df, [origin], horizon)  # target y here is never used for fitting
    return np.exp(model.predict(test[feats]))


def rolling_origin_backtest(df: pd.DataFrame, first_origin: int, step: int,
                            horizon: int = HORIZON, models: tuple[str, ...] = ("seasonal_naive", "ets", "gbm")
                            ) -> pd.DataFrame:
    """Expanding-window backtest; returns one row per (origin, horizon, model)."""
    out = []
    for origin in range(first_origin, len(df) - horizon, step):
        hist = df.iloc[:origin + 1]  # nothing after the origin is visible
        actual = df["cnt"].to_numpy()[origin + 1:origin + 1 + horizon]
        preds = {
            "seasonal_naive": lambda: seasonal_naive(hist, horizon),
            "ets": lambda: ets_forecast(hist, horizon),
            "gbm": lambda: gbm_forecast(df.iloc[:origin + 1 + horizon], origin, horizon),
        }
        for name in models:
            p = preds[name]()
            for h in range(horizon):
                out.append({"origin": origin, "date": df["dteday"].iloc[origin + 1 + h], "h": h + 1,
                            "model": name, "actual": actual[h], "pred": float(p[h])})
    return pd.DataFrame(out)


def summarise(bt: pd.DataFrame) -> pd.DataFrame:
    """MAE, RMSE, MAPE and WAPE per model."""
    g = bt.assign(err=bt.pred - bt.actual).assign(ae=lambda d: d.err.abs())
    res = g.groupby("model").apply(lambda d: pd.Series({
        "mae": d.ae.mean(), "rmse": float(np.sqrt((d.err ** 2).mean())),
        "mape_pct": 100 * (d.ae / d.actual).mean(), "wape_pct": 100 * d.ae.sum() / d.actual.sum(),
        "n": len(d)}), include_groups=False)
    return res
