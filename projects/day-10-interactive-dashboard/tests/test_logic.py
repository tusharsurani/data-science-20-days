from datetime import date

import pandas as pd
import pytest

import analytics as an
import data


def test_clean_decodes_and_converts_units(df):
    assert df.loc[0, "season_name"] == "Winter" and df.loc[0, "weather"] == "Clear"
    assert df.loc[0, "temp_c"] == pytest.approx(0.2 * 47 - 8)
    assert df.loc[0, "humidity_pct"] == pytest.approx(50)
    assert df.loc[0, "year"] == 2011
    assert df["date"].is_monotonic_increasing


def test_clean_rejects_bad_input(raw):
    with pytest.raises(ValueError):
        data.clean(raw.drop(columns=["cnt"]))
    bad = raw.copy(); bad.loc[0, "cnt"] = -1
    with pytest.raises(ValueError):
        data.clean(bad)


def test_filters_combine(df):
    f = an.default_filters(df)
    assert len(an.apply_filters(df, f)) == len(df)
    g = an.Filters(date(2011, 1, 10), date(2011, 1, 20), ("Winter",), ("Clear",), f.day_types)
    out = an.apply_filters(df, g)
    assert out["date"].between("2011-01-10", "2011-01-20").all()
    assert (out["weather"] == "Clear").all() and not out.empty
    none = an.apply_filters(df, an.Filters(f.start, f.end, ("Fall",), f.weather, f.day_types))
    assert none.empty


def test_kpis_match_manual_sums(df):
    k = an.kpis(df)
    assert k["days"] == 60
    assert k["total_rentals"] == df["cnt"].sum()
    assert k["avg_daily"] == pytest.approx(df["cnt"].mean())
    assert k["peak_day_rentals"] == df["cnt"].max()
    assert 0 < k["registered_share_pct"] < 100


def test_kpis_empty_selection(df):
    assert all(v is None for v in an.kpis(df.iloc[0:0]).values())


def test_views_shapes_and_consistency(df):
    m = an.monthly_trend(df)
    assert set(m["month_name"]) == {"Jan", "Feb"}
    w = an.weekday_profile(df)
    assert set(w["rider_type"]) == {"casual", "registered"} and len(w) == 14
    t = an.temperature_response(df)
    assert t["days"].sum() == len(df)
    assert an.temperature_response(df.iloc[0:0]).empty
