"""Prepare data, compute headline numbers and save a static overview chart."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

import analytics as an  # noqa: E402
import data  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    df = data.load()
    k = an.kpis(df)
    m = an.monthly_trend(df)
    y = df.groupby("year")["cnt"].mean()
    wk = an.weekday_profile(df).pivot(index="weekday_name", columns="rider_type", values="avg_daily")
    wd = df.groupby("day_type")[["casual", "registered"]].mean()
    by_weather = df.groupby("weather")["cnt"].agg(["mean", "size"])
    corr = float(df["temp_c"].corr(df["cnt"]))
    metrics = {
        "rows": int(len(df)), "date_min": str(df.date.min().date()), "date_max": str(df.date.max().date()),
        "kpis_all_days": k,
        "avg_daily_by_year": {int(a): float(b) for a, b in y.items()},
        "year_growth_pct": float(100 * (y[2012] / y[2011] - 1)),
        "casual_share_pct_working": float(100 * wd.loc["Working day", "casual"] / wd.loc["Working day"].sum()),
        "casual_share_pct_weekend": float(100 * wd.loc["Weekend/holiday", "casual"] / wd.loc["Weekend/holiday"].sum()),
        "avg_daily_by_weather": {a: float(r["mean"]) for a, r in by_weather.iterrows()},
        "days_by_weather": {a: int(r["size"]) for a, r in by_weather.iterrows()},
        "temp_cnt_correlation": corr,
    }
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / "metrics.json").write_text(json.dumps(metrics, indent=2))

    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    for yr, g in m.groupby("year"):
        ax[0].plot(g["month"], g["avg_daily"], marker="o", label=str(yr))
    ax[0].set(title="Avg daily rentals by month", xlabel="Month", ylabel="Rentals/day"); ax[0].legend()
    wk.reindex(data.WEEKDAYS).plot.bar(ax=ax[1], rot=0)
    ax[1].set(title="Avg daily rentals by weekday", xlabel="", ylabel="Rentals/day")
    ax[2].scatter(df["temp_c"], df["cnt"], c=df["year"].map({2011: "#1f77b4", 2012: "#d95f02"}), s=10)
    ax[2].set(title=f"Rentals vs temperature (r={corr:.2f}; blue 2011, orange 2012)", xlabel="°C", ylabel="Rentals/day")
    fig.tight_layout()
    fig.savefig(ROOT / "results" / "overview.png", dpi=110)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
