"""Download the UCI Bike Sharing data and load it into SQLite."""
from __future__ import annotations

import io
import sqlite3
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd

URL = "https://archive.ics.uci.edu/static/public/275/bike+sharing+dataset.zip"
SQL_DIR = Path(__file__).resolve().parents[1] / "sql"

# The UCI file stores weather as min-max scaled values; these are the documented maxima.
TEMP_MAX_C, HUM_MAX, WIND_MAX = 41.0, 100.0, 67.0


def download(data_dir: Path) -> tuple[Path, Path]:
    """Fetch day.csv and hour.csv into data_dir (skipped if already present)."""
    day, hour = data_dir / "day.csv", data_dir / "hour.csv"
    if day.exists() and hour.exists():
        return day, hour
    data_dir.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(URL, timeout=60) as resp:
        payload = resp.read()
    with zipfile.ZipFile(io.BytesIO(payload)) as zf:
        for name in ("day.csv", "hour.csv"):
            (data_dir / name).write_bytes(zf.read(name))
    return day, hour


def prepare_daily(df: pd.DataFrame) -> pd.DataFrame:
    """Rescale normalised weather columns to physical units and keep schema columns."""
    out = df.copy()
    out["temp_c"] = out["temp"] * TEMP_MAX_C
    out["hum_pct"] = out["hum"] * HUM_MAX
    out["windspeed_kmh"] = out["windspeed"] * WIND_MAX
    return out[["instant", "dteday", "season", "yr", "mnth", "holiday", "weekday",
                "workingday", "weathersit", "temp_c", "hum_pct", "windspeed_kmh",
                "casual", "registered", "cnt"]]


def build_database(daily: pd.DataFrame, hourly: pd.DataFrame,
                   path: str | Path = ":memory:") -> sqlite3.Connection:
    """Create the schema and load both tables. `daily` is raw UCI day.csv layout."""
    con = sqlite3.connect(str(path))
    con.execute("PRAGMA foreign_keys = ON")
    con.executescript((SQL_DIR / "schema.sql").read_text())
    prepare_daily(daily).to_sql("daily", con, if_exists="append", index=False)
    hourly[["instant", "dteday", "hr", "weathersit", "casual", "registered", "cnt"]] \
        .to_sql("hourly", con, if_exists="append", index=False)
    con.commit()
    return con
