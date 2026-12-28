"""Data loading, pipelines and cost-based threshold selection."""
from __future__ import annotations

import io
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SEED = 42
URL = "https://archive.ics.uci.edu/static/public/222/bank+marketing.zip"
TARGET = "y"
LEAKY = "duration"  # call length is only known after the call has happened
CATEGORICAL = ["job", "marital", "education", "default", "housing", "loan",
               "contact", "month", "poutcome"]
NUMERIC = ["age", "balance", "day", "campaign", "previous", "pdays_contacted_before",
           "pdays"]


def load_data(data_dir: Path) -> pd.DataFrame:
    """Download bank-full.csv (first run) from UCI and return it in file order."""
    csv = data_dir / "bank-full.csv"
    if not csv.exists():
        data_dir.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(URL, timeout=60) as r:
            outer = zipfile.ZipFile(io.BytesIO(r.read()))
        inner = zipfile.ZipFile(io.BytesIO(outer.read("bank.zip")))
        csv.write_bytes(inner.read("bank-full.csv"))
    return pd.read_csv(csv, sep=";")


def prepare(df: pd.DataFrame, drop_duration: bool = True) -> tuple[pd.DataFrame, pd.Series]:
    """Row-wise cleaning only (no fitted statistics). Returns features and 0/1 target."""
    y = (df[TARGET] == "yes").astype(int)
    X = df.drop(columns=[TARGET]).copy()
    # pdays == -1 means "never contacted before"; make that explicit
    X["pdays_contacted_before"] = (X["pdays"] >= 0).astype(int)
    X["pdays"] = X["pdays"].where(X["pdays"] >= 0, 0)
    if drop_duration:
        X = X.drop(columns=[LEAKY])
    return X, y


def random_split(X: pd.DataFrame, y: pd.Series, test_frac: float = 0.2):
    """Stratified random split (main evaluation)."""
    return train_test_split(X, y, test_size=test_frac, stratify=y, random_state=SEED)


def chronological_split(X: pd.DataFrame, y: pd.Series, test_frac: float = 0.2):
    """File order is chronological (May 2008 to Nov 2010): last rows are the test set."""
    n_test = int(round(len(X) * test_frac))
    cut = len(X) - n_test
    return X.iloc[:cut], X.iloc[cut:], y.iloc[:cut], y.iloc[cut:]


def _preprocess(numeric: list[str], scale: bool) -> ColumnTransformer:
    num = StandardScaler() if scale else "passthrough"
    return ColumnTransformer([
        ("num", num, numeric),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
    ])


def make_models(columns: list[str]) -> dict[str, Pipeline]:
    numeric = [c for c in NUMERIC + ["duration"] if c in columns]
    return {
        "Prior baseline": Pipeline([("model", DummyClassifier(strategy="prior"))]),
        "Logistic regression": Pipeline([
            ("prep", _preprocess(numeric, scale=True)),
            ("model", LogisticRegression(max_iter=1000))]),
        "Gradient boosting": Pipeline([
            ("prep", _preprocess(numeric, scale=False)),
            ("model", HistGradientBoostingClassifier(
                max_iter=200, learning_rate=0.05, max_leaf_nodes=15,
                l2_regularization=1.0, random_state=SEED))]),
    }


def net_value(y_true: np.ndarray, proba: np.ndarray, threshold: float,
              call_cost: float, sale_value: float) -> float:
    """Profit of calling everyone with proba >= threshold.

    Each call costs `call_cost`; each subscription gains `sale_value`.
    """
    called = np.asarray(proba) >= threshold
    return float((np.asarray(y_true)[called] * sale_value - call_cost).sum())


def best_threshold(y_true: np.ndarray, proba: np.ndarray, call_cost: float,
                   sale_value: float, grid: np.ndarray | None = None) -> tuple[float, float]:
    """Grid-search the threshold with the highest net value. Returns (threshold, value)."""
    grid = np.linspace(0.01, 0.9, 90) if grid is None else grid
    vals = np.array([net_value(y_true, proba, t, call_cost, sale_value) for t in grid])
    i = int(vals.argmax())
    return float(grid[i]), float(vals[i])


def oof_proba(model: Pipeline, X: pd.DataFrame, y: pd.Series, n_splits: int = 5) -> np.ndarray:
    """Out-of-fold probabilities; preprocessing is refit inside every fold."""
    cv = StratifiedKFold(n_splits, shuffle=True, random_state=SEED)
    return cross_val_predict(model, X, y, cv=cv, method="predict_proba")[:, 1]
