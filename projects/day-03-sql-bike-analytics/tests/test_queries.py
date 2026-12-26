"""Tests use a tiny SIMULATED fixture (not real data) with hand-computable answers."""
import pandas as pd
import pytest

from db import build_database
from queries import query_files, run_all, run_query


def make_fixture() -> tuple[pd.DataFrame, pd.DataFrame]:
    # 2011: Jan 1-3 and Feb 1; 2012: Jan 1 and Feb 1 (yr=1)
    rows = [  # dteday, yr, mnth, weekday, workingday, weathersit, season, casual, registered
        ("2011-01-01", 0, 1, 6, 0, 1, 1, 10, 90),
        ("2011-01-02", 0, 1, 0, 0, 2, 1, 20, 80),
        ("2011-01-03", 0, 1, 1, 1, 1, 1, 5, 95),
        ("2011-02-01", 0, 2, 2, 1, 3, 1, 10, 40),
        ("2012-01-01", 1, 1, 0, 0, 1, 1, 30, 170),
        ("2012-02-01", 1, 2, 3, 1, 2, 1, 20, 130),
    ]
    daily = pd.DataFrame(rows, columns=["dteday", "yr", "mnth", "weekday", "workingday",
                                        "weathersit", "season", "casual", "registered"])
    daily["instant"] = range(1, len(daily) + 1)
    daily["cnt"] = daily.casual + daily.registered
    daily["holiday"] = 0
    daily["temp"], daily["hum"], daily["windspeed"] = 0.5, 0.5, 0.1
    # two hours per day: hour 8 gets 60% of the day's rentals, hour 17 gets 40%
    hrows = []
    for r in daily.itertuples():
        hrows.append((r.dteday, 8, r.weathersit, 0, 0, round(r.cnt * 0.6)))
        hrows.append((r.dteday, 17, r.weathersit, 0, 0, r.cnt - round(r.cnt * 0.6)))
    hourly = pd.DataFrame(hrows, columns=["dteday", "hr", "weathersit", "casual",
                                          "registered", "cnt"])
    hourly["instant"] = range(1, len(hourly) + 1)
    return daily, hourly


@pytest.fixture()
def con():
    daily, hourly = make_fixture()
    c = build_database(daily, hourly)
    yield c
    c.close()


def test_there_are_eight_query_files():
    assert len(query_files()) == 8


def test_all_queries_run(con):
    res = run_all(con)
    assert len(res) == 8


def test_units_rescaled(con):
    t, h, w = con.execute("SELECT temp_c, hum_pct, windspeed_kmh FROM daily LIMIT 1").fetchone()
    assert (t, h, w) == (pytest.approx(20.5), pytest.approx(50), pytest.approx(6.7))


def test_foreign_keys_enforced(con):
    with pytest.raises(Exception):
        con.execute("INSERT INTO hourly VALUES (999,'1999-01-01',0,1,0,0,0)")


def test_yoy_growth(con):
    q1 = run_all(con)["q1_monthly_yoy_growth"].set_index(["year", "month"])
    assert q1.loc[(2011, 1), "rentals"] == 300
    assert pd.isna(q1.loc[(2011, 1), "yoy_growth_pct"])  # no earlier year
    # LAG(12) is row-based, so it is only a year-on-year value when all 12 months exist;
    # the fixture has 2 months per year, so growth must be NULL here (main.py checks 24 months).
    assert q1["yoy_growth_pct"].isna().all()
    assert q1.loc[(2012, 1), "rentals"] == 200


def test_casual_share_by_weekday(con):
    q5 = run_all(con)["q5_registered_share_by_weekday"].set_index("weekday_name")
    assert q5.loc["Sat", "casual_share_pct"] == 10.0   # 10 of 100
    assert q5.loc["Sun", "casual_share_pct"] == 16.7   # (20+30) of 300


def test_peak_hour_is_hour_8(con):
    q3 = run_all(con)["q3_peak_hours"]
    assert (q3[q3["rank"] == 1].hour == 8).all()
    assert set(q3.day_type) == {"Working day", "Non-working day"}


def test_temperature_band_case(con):
    q6 = run_all(con)["q6_temperature_bands"]
    assert q6.temp_band.tolist() == ["5: 20-25 C"]   # 20.5 C
    assert q6.days.iloc[0] == 6


def test_cumulative_share_reaches_100(con):
    q7 = run_all(con)["q7_cumulative_share"]
    assert q7.groupby("year").cumulative_share_pct.last().eq(100.0).all()


def test_one_best_day_per_month(con):
    q8 = run_all(con)["q8_top_days_per_month"]
    assert len(q8) == 4   # 4 distinct year-months in the fixture
    jan11 = q8[q8.dteday.str.startswith("2011-01")].iloc[0]
    assert jan11.cnt == 100 and jan11.dteday == "2011-01-01"


def test_rolling_window_excludes_current_day(con):
    # fixture has < 8 days, so no row has a full 7-day trailing window
    q4 = run_query(con, [p for p in query_files() if p.stem.startswith("q4")][0])
    assert q4.empty
