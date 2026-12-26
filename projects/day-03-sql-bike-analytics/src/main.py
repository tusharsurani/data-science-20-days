"""Load the bike data into SQLite, run eight SQL questions, check them, write results."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from db import build_database, download
from queries import run_all

ROOT = Path(__file__).resolve().parents[1]
DATA, RESULTS = ROOT / "data", ROOT / "results"


def cross_check(daily: pd.DataFrame, hourly: pd.DataFrame,
                res: dict[str, pd.DataFrame]) -> dict[str, bool]:
    """Recompute some SQL answers independently in pandas."""
    d = daily.assign(year=2011 + daily.yr)
    monthly = d.groupby(["year", "mnth"]).cnt.sum().reset_index()
    q1 = res["q1_monthly_yoy_growth"]
    m = monthly.merge(q1, left_on=["year", "mnth"], right_on=["year", "month"])
    wd = hourly.drop(columns="workingday").merge(daily[["dteday", "workingday"]], on="dteday")
    top = wd[wd.workingday == 1].groupby("hr").cnt.mean().idxmax()
    q3 = res["q3_peak_hours"]
    cas = daily.groupby("weekday")[["casual", "cnt"]].sum()
    q5 = res["q5_registered_share_by_weekday"]
    return {
        "q1_monthly_totals_match": bool((m.cnt == m.rentals).all() and len(m) == 24),
        "q3_top_working_hour_matches": bool(
            q3[q3.day_type == "Working day"].query("rank == 1").hour.iloc[0] == top),
        "q5_casual_share_matches": bool(
            ((100 * cas.casual / cas.cnt).round(1).values == q5.casual_share_pct.values).all()),
        "hourly_sums_equal_daily": bool(
            hourly.groupby("dteday").cnt.sum().eq(daily.set_index("dteday").cnt).all()),
    }


def chart(res: dict[str, pd.DataFrame]) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    q1 = res["q1_monthly_yoy_growth"]
    for year, g in q1.groupby("year"):
        axes[0].plot(g.month, g.rentals / 1000, marker="o", label=str(year))
    axes[0].set(title="Monthly rentals (Q1)", xlabel="Month", ylabel="Rentals (thousands)")
    axes[0].set_xticks(range(1, 13))
    axes[0].legend()
    q6 = res["q6_temperature_bands"]
    axes[1].bar(q6.temp_band.str[3:], q6.avg_daily_rentals, color="#4c78a8")
    axes[1].set(title="Avg daily rentals by temperature (Q6)", ylabel="Rentals per day")
    axes[1].tick_params(axis="x", rotation=30)
    fig.tight_layout()
    fig.savefig(RESULTS / "overview.png", dpi=130)
    plt.close(fig)


def main() -> None:
    RESULTS.mkdir(exist_ok=True)
    day_csv, hour_csv = download(DATA)
    daily, hourly = pd.read_csv(day_csv), pd.read_csv(hour_csv)
    (DATA / "bikes.db").unlink(missing_ok=True)  # always rebuild from the CSVs
    con = build_database(daily, hourly, DATA / "bikes.db")
    res = run_all(con)
    for name, df in res.items():
        df.to_csv(RESULTS / f"{name}.csv", index=False)
        print(f"\n== {name} ==\n{df.head(12).to_string(index=False)}")
    checks = cross_check(daily, hourly, res)
    chart(res)

    q1, q2, q3, q4, q5, q6, q7, q8 = (res[k] for k in sorted(res))
    y = q1.groupby("year").rentals.sum()
    metrics = {
        "rows": {"daily": len(daily), "hourly": len(hourly)},
        "queries": len(res),
        "total_rentals_2011": int(y[2011]),
        "total_rentals_2012": int(y[2012]),
        "yoy_growth_pct_total": round(100 * (y[2012] / y[2011] - 1), 1),
        "yoy_growth_pct_min_month": float(q1.yoy_growth_pct.min()),
        "yoy_growth_pct_max_month": float(q1.yoy_growth_pct.max()),
        "working_day_peak_hours": q3[q3.day_type == "Working day"].hour.tolist(),
        "non_working_day_peak_hours": q3[q3.day_type != "Working day"].hour.tolist(),
        "casual_share_pct_by_weekday": dict(zip(q5.weekday_name, q5.casual_share_pct)),
        "avg_daily_rentals_by_temp_band": dict(zip(q6.temp_band, q6.avg_daily_rentals)),
        "largest_drop_vs_trailing_avg": q4.iloc[0].to_dict(),
        "share_of_year_by_end_of_june_pct": {
            int(r.year): float(r.cumulative_share_pct) for r in q7[q7.month == 6].itertuples()},
        "cross_checks": checks,
    }
    (RESULTS / "metrics.json").write_text(json.dumps(metrics, indent=2, default=str))
    print("\nCross-checks:", checks)
    assert all(checks.values()), "SQL results disagree with pandas"


if __name__ == "__main__":
    main()
