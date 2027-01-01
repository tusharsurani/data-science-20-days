"""Pure functions behind the dashboard: filters, KPIs and the data for each view."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date

import pandas as pd

from data import MONTHS, WEEKDAYS


@dataclass(frozen=True)
class Filters:
    start: date
    end: date
    seasons: tuple[str, ...]
    weather: tuple[str, ...]
    day_types: tuple[str, ...]


def default_filters(df: pd.DataFrame) -> Filters:
    return Filters(df["date"].min().date(), df["date"].max().date(),
                   tuple(sorted(df["season_name"].unique())),
                   tuple(sorted(df["weather"].unique())),
                   tuple(sorted(df["day_type"].unique())))


def apply_filters(df: pd.DataFrame, f: Filters) -> pd.DataFrame:
    m = (df["date"].between(pd.Timestamp(f.start), pd.Timestamp(f.end))
         & df["season_name"].isin(f.seasons)
         & df["weather"].isin(f.weather)
         & df["day_type"].isin(f.day_types))
    return df[m]


def kpis(df: pd.DataFrame) -> dict[str, float | None]:
    """Headline numbers; None when the selection is empty."""
    if df.empty:
        return {k: None for k in ("days", "total_rentals", "avg_daily", "peak_day_rentals",
                                  "registered_share_pct")}
    total = float(df["cnt"].sum())
    return {"days": int(len(df)), "total_rentals": total, "avg_daily": total / len(df),
            "peak_day_rentals": float(df["cnt"].max()),
            "registered_share_pct": 100 * float(df["registered"].sum()) / total}


def monthly_trend(df: pd.DataFrame) -> pd.DataFrame:
    """Average daily rentals per calendar month and year (view 1)."""
    g = df.groupby(["year", "month"], as_index=False)["cnt"].mean().rename(columns={"cnt": "avg_daily"})
    g["month_name"] = g["month"].map(lambda m: MONTHS[m - 1])
    return g


def weekday_profile(df: pd.DataFrame) -> pd.DataFrame:
    """Average casual vs registered rentals by weekday (view 2)."""
    g = df.groupby("weekday_name")[["casual", "registered"]].mean().reindex(WEEKDAYS).dropna(how="all")
    return g.reset_index().melt("weekday_name", var_name="rider_type", value_name="avg_daily")


def temperature_response(df: pd.DataFrame, bin_width: float = 5.0) -> pd.DataFrame:
    """Mean rentals per temperature bin, by weather type (view 3)."""
    if df.empty:
        return pd.DataFrame(columns=["temp_bin", "weather", "avg_daily", "days"])
    d = df.assign(temp_bin=(df["temp_c"] // bin_width) * bin_width + bin_width / 2)
    g = d.groupby(["temp_bin", "weather"], as_index=False).agg(avg_daily=("cnt", "mean"), days=("cnt", "size"))
    return g
