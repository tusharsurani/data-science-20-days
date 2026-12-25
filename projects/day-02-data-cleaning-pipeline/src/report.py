"""Before/after data quality report."""
from __future__ import annotations

import pandas as pd


def quality_report(df: pd.DataFrame) -> dict:
    """Shape, per-column missing counts, duplicate rows and dtypes."""
    return {
        "rows": int(len(df)),
        "columns": int(df.shape[1]),
        "total_missing_cells": int(df.isna().sum().sum()),
        "missing_by_column": {c: int(n) for c, n in df.isna().sum().items() if n > 0},
        "duplicate_rows": int(df.duplicated().sum()),
    }


def compare(before: dict, after: dict) -> pd.DataFrame:
    """Side-by-side table of the headline numbers."""
    keys = ["rows", "columns", "total_missing_cells", "duplicate_rows"]
    return pd.DataFrame({"before": [before[k] for k in keys],
                         "after": [after[k] for k in keys]}, index=keys)
