"""Download UCI Bike Sharing, run the rolling-origin backtest, write metrics and charts."""
from __future__ import annotations

import io
import json
import urllib.request
import zipfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from forecast import rolling_origin_backtest, summarise

URL = "https://archive.ics.uci.edu/static/public/275/bike+sharing+dataset.zip"
ROOT = Path(__file__).resolve().parents[1]
FIRST_ORIGIN, STEP = 364, 14  # one full year of history before the first forecast
COLORS = {"seasonal_naive": "#888888", "ets": "#1f77b4", "gbm": "#d95f02"}


def load(data_dir: Path) -> pd.DataFrame:
    path = data_dir / "day.csv"
    if not path.exists():
        data_dir.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(URL, timeout=60) as r:
            payload = r.read()
        with zipfile.ZipFile(io.BytesIO(payload)) as zf:
            path.write_bytes(zf.read("day.csv"))
    df = pd.read_csv(path).sort_values("dteday").reset_index(drop=True)
    assert pd.to_datetime(df.dteday).diff().dropna().eq(pd.Timedelta(days=1)).all(), "gaps in dates"
    return df


def main() -> None:
    df = load(ROOT / "data")
    bt = rolling_origin_backtest(df, FIRST_ORIGIN, STEP)
    summ = summarise(bt)
    by_h = bt.assign(ae=(bt.pred - bt.actual).abs()).groupby(["model", "h"]).ae.mean().unstack(0)
    # Paired view: share of origins where each model beats seasonal naive on 7-day MAE.
    per_origin = bt.assign(ae=(bt.pred - bt.actual).abs()).groupby(["origin", "model"]).ae.mean().unstack()
    wins = {m: float((per_origin[m] < per_origin["seasonal_naive"]).mean()) for m in ("ets", "gbm")}
    n_origins = int(bt.origin.nunique())

    metrics = {
        "dataset_days": len(df), "first_origin_date": df.dteday[FIRST_ORIGIN], "origins": n_origins,
        "step_days": STEP, "horizon_days": 7,
        "overall": summ.round(2).to_dict(orient="index"),
        "mae_by_horizon": by_h.round(1).to_dict(),
        "share_origins_beating_seasonal_naive": wins,
    }
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / "metrics.json").write_text(json.dumps(metrics, indent=2))
    bt.to_csv(ROOT / "results" / "backtest_predictions.csv", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    d1 = bt[bt.h == 1].assign(date=lambda d: pd.to_datetime(d.date))
    a = d1[d1.model == "gbm"]
    axes[0].plot(a.date, a.actual, color="black", lw=1, label="actual (h=1)")
    for m in COLORS:
        s = d1[d1.model == m]
        axes[0].plot(s.date, s.pred, color=COLORS[m], lw=1, alpha=.9, label=m)
    axes[0].set(title="One-day-ahead forecasts at each origin", ylabel="daily rentals")
    axes[0].legend(fontsize=8); axes[0].tick_params(axis="x", rotation=30)
    for m in COLORS:
        axes[1].plot(by_h.index, by_h[m], marker="o", color=COLORS[m], label=m)
    axes[1].set(title="MAE by forecast horizon", xlabel="days ahead", ylabel="MAE (rentals)")
    axes[1].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(ROOT / "results" / "backtest.png", dpi=130)
    print(summ.round(1)); print("wins vs naive:", wins)


if __name__ == "__main__":
    main()
