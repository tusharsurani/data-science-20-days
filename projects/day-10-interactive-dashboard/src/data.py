"""Loading and cleaning the UCI Bike Sharing daily data (no Streamlit imports)."""
from __future__ import annotations

import io
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd

URL = "https://archive.ics.uci.edu/static/public/275/bike+sharing+dataset.zip"
ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"

SEASONS = {1: "Winter", 2: "Spring", 3: "Summer", 4: "Fall"}
WEATHER = {1: "Clear", 2: "Mist/cloudy", 3: "Light rain/snow", 4: "Heavy rain/snow"}
WEEKDAYS = ["Sun", "Mon", "Tue", "Wed", "Thu", "Fri", "Sat"]
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
REQUIRED = ["dteday", "season", "yr", "mnth", "holiday", "weekday", "workingday",
            "weathersit", "temp", "atemp", "hum", "windspeed", "casual", "registered", "cnt"]


def download(data_dir: Path = DATA_DIR) -> Path:
    """Fetch day.csv into data_dir once and return its path."""
    path = data_dir / "day.csv"
    if not path.exists():
        data_dir.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(URL, timeout=60) as r:
            payload = r.read()
        with zipfile.ZipFile(io.BytesIO(payload)) as zf:
            path.write_bytes(zf.read("day.csv"))
    return path


def clean(raw: pd.DataFrame) -> pd.DataFrame:
    """Decode the coded columns and convert normalised weather to physical units.

    Per the dataset documentation: temp is (t - t_min) / (t_max - t_min) with
    t_min=-8 and t_max=39 (degrees C), hum is divided by 100, windspeed by 67.
    """
    missing = [c for c in REQUIRED if c not in raw.columns]
    if missing:
        raise ValueError(f"missing columns: {missing}")
    df = raw[REQUIRED].copy()
    df["date"] = pd.to_datetime(df.pop("dteday"))
    df = df.sort_values("date").reset_index(drop=True)
    if df["cnt"].lt(0).any() or df.isna().any().any():
        raise ValueError("negative counts or missing values")
    df["year"] = df["yr"].map({0: 2011, 1: 2012})
    df["month"] = df["mnth"]
    df["season_name"] = df["season"].map(SEASONS)
    df["weather"] = df["weathersit"].map(WEATHER)
    df["weekday_name"] = df["weekday"].map(dict(enumerate(WEEKDAYS)))
    df["day_type"] = df["workingday"].map({1: "Working day", 0: "Weekend/holiday"})
    df["temp_c"] = df["temp"] * 47 - 8
    df["humidity_pct"] = df["hum"] * 100
    df["wind_kmh"] = df["windspeed"] * 67
    return df.drop(columns=["yr", "mnth", "season", "weathersit", "weekday", "workingday"])


def load(data_dir: Path = DATA_DIR) -> pd.DataFrame:
    return clean(pd.read_csv(download(data_dir)))
