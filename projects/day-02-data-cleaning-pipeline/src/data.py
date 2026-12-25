"""Download and load the raw Titanic CSV (seaborn-data copy)."""
from __future__ import annotations

import urllib.request
from pathlib import Path

import pandas as pd

URL = "https://raw.githubusercontent.com/mwaskom/seaborn-data/master/titanic.csv"
DATA_PATH = Path(__file__).resolve().parents[1] / "data" / "titanic.csv"


def load_raw(path: Path = DATA_PATH) -> pd.DataFrame:
    """Load the CSV, downloading it first if it is not cached in data/."""
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(URL, path)
    return pd.read_csv(path)
