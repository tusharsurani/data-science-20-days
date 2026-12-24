"""Download and load the penguins CSV (seaborn-data copy of Palmer Penguins)."""
from __future__ import annotations

import urllib.request
from pathlib import Path

import pandas as pd

URL = "https://raw.githubusercontent.com/mwaskom/seaborn-data/master/penguins.csv"
DATA_PATH = Path(__file__).resolve().parents[1] / "data" / "penguins.csv"


def load_penguins(path: Path = DATA_PATH) -> pd.DataFrame:
    """Load the CSV, downloading it first if it is not cached in data/."""
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(URL, path)
    return pd.read_csv(path)
