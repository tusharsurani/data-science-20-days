import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import data  # noqa: E402


@pytest.fixture
def raw() -> pd.DataFrame:
    """Small offline fixture in the UCI day.csv schema (simulated values for testing)."""
    dates = pd.date_range("2011-01-01", periods=60, freq="D")
    n = len(dates)
    return pd.DataFrame({
        "instant": range(1, n + 1), "dteday": dates.strftime("%Y-%m-%d"),
        "season": [1] * 31 + [2] * 29, "yr": [0] * n, "mnth": [1] * 31 + [2] * 29,
        "holiday": [0] * n, "weekday": [(d.day_of_week + 1) % 7 for d in dates],
        "workingday": [int(d.day_of_week < 5) for d in dates],
        "weathersit": [1, 2, 3] * 20, "temp": [0.2 + 0.005 * i for i in range(n)],
        "atemp": [0.2] * n, "hum": [0.5] * n, "windspeed": [0.2] * n,
        "casual": [100 + i for i in range(n)], "registered": [400 + 2 * i for i in range(n)],
        "cnt": [500 + 3 * i for i in range(n)],
    })


@pytest.fixture
def df(raw: pd.DataFrame) -> pd.DataFrame:
    return data.clean(raw)
