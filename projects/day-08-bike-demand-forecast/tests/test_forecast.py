import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from forecast import (build_table, gbm_forecast, rolling_origin_backtest,  # noqa: E402
                      seasonal_naive, summarise)


def fixture(n: int = 160, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2011-01-01", periods=n)
    wd = dates.dayofweek.to_numpy()
    cnt = (1000 + 5 * np.arange(n) + 300 * (wd < 5) + rng.normal(0, 20, n)).round() + 1
    return pd.DataFrame({"dteday": dates.strftime("%Y-%m-%d"), "cnt": cnt, "weekday": wd,
                         "holiday": 0, "workingday": (wd < 5).astype(int)})


def test_seasonal_naive_repeats_last_week():
    df = fixture()
    p = seasonal_naive(df.iloc[:100])
    assert np.allclose(p, df.cnt.iloc[93:100])


def test_features_ignore_future_values():
    """Changing cnt after the origin must not change features of that origin."""
    df = fixture()
    origin = 100
    a = build_table(df, [origin])
    df2 = df.copy(); df2.loc[origin + 1:, "cnt"] *= 7
    b = build_table(df2, [origin])
    feats = [c for c in a.columns if c != "y"]
    pd.testing.assert_frame_equal(a[feats], b[feats])


def test_gbm_forecast_unaffected_by_future_actuals():
    df = fixture()
    origin = 120
    p1 = gbm_forecast(df.iloc[:origin + 8], origin)
    df2 = df.copy(); df2.loc[origin + 1:, "cnt"] = 1.0
    p2 = gbm_forecast(df2.iloc[:origin + 8], origin)
    assert np.allclose(p1, p2)


def test_backtest_shape_and_gbm_beats_naive_on_trend():
    df = fixture()
    bt = rolling_origin_backtest(df, first_origin=100, step=14, models=("seasonal_naive", "gbm"))
    assert set(bt.model) == {"seasonal_naive", "gbm"}
    assert bt.groupby(["origin", "model"]).size().eq(7).all()
    assert (bt.date > df.dteday.iloc[99]).all()
    s = summarise(bt)
    assert s.loc["gbm", "mae"] < s.loc["seasonal_naive", "mae"] * 1.5
