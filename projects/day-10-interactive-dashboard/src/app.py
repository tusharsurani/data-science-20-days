"""Streamlit interface. Run: streamlit run src/app.py"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analytics as an  # noqa: E402
import data  # noqa: E402


@st.cache_data
def get_data() -> pd.DataFrame:
    return data.load()


def main() -> None:
    st.set_page_config(page_title="Bike sharing dashboard", layout="wide")
    st.title("Bike sharing demand, Washington DC (2011-2012)")
    df = get_data()
    d = an.default_filters(df)

    with st.sidebar:
        st.header("Filters")
        rng = st.date_input("Date range", (d.start, d.end), min_value=d.start, max_value=d.end)
        seasons = st.multiselect("Season", d.seasons, default=d.seasons)
        weather = st.multiselect("Weather", d.weather, default=d.weather)
        day_types = st.multiselect("Day type", d.day_types, default=d.day_types)
    if len(rng) != 2:
        st.info("Pick an end date.")
        return
    sel = an.apply_filters(df, an.Filters(rng[0], rng[1], tuple(seasons), tuple(weather), tuple(day_types)))
    if sel.empty:
        st.warning("No days match these filters.")
        return

    k = an.kpis(sel)
    c = st.columns(4)
    c[0].metric("Days selected", f"{k['days']:,}")
    c[1].metric("Total rentals", f"{k['total_rentals']:,.0f}")
    c[2].metric("Average per day", f"{k['avg_daily']:,.0f}")
    c[3].metric("Registered share", f"{k['registered_share_pct']:.0f}%")

    t1, t2, t3 = st.tabs(["Growth and seasonality", "Who rides when", "Temperature and weather"])
    with t1:
        m = an.monthly_trend(sel)
        fig = px.line(m, x="month_name", y="avg_daily", color=m["year"].astype(str), markers=True,
                      category_orders={"month_name": data.MONTHS},
                      labels={"avg_daily": "Average rentals per day", "month_name": "Month", "color": "Year"})
        st.plotly_chart(fig, width="stretch")
        st.caption("Each year peaks in summer/early autumn; 2012 sits well above 2011 in every month.")
    with t2:
        w = an.weekday_profile(sel)
        fig = px.bar(w, x="weekday_name", y="avg_daily", color="rider_type", barmode="group",
                     category_orders={"weekday_name": data.WEEKDAYS},
                     labels={"avg_daily": "Average rentals per day", "weekday_name": "Weekday", "rider_type": "Rider"})
        st.plotly_chart(fig, width="stretch")
        st.caption("Registered riders dominate weekdays; casual riders rise at weekends.")
    with t3:
        tr = an.temperature_response(sel)
        fig = px.scatter(tr, x="temp_bin", y="avg_daily", color="weather", size="days",
                         labels={"temp_bin": "Temperature (°C, bin centre)", "avg_daily": "Average rentals per day"})
        st.plotly_chart(fig, width="stretch")
        st.caption("Marker size = number of days in the bin. Sparse bins are noisy. Year growth is not controlled for.")


main()
