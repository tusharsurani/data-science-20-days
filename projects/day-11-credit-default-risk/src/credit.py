"""Data loading, models, calibration and lending-policy economics."""
from __future__ import annotations

import io
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.dummy import DummyClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

SEED = 42
URL = "https://archive.ics.uci.edu/static/public/350/default+of+credit+card+clients.zip"
TARGET = "default"
# SEX is excluded from the features on purpose (see README); it is kept for nothing else.
DROPPED = ["ID", "SEX"]


def load_data(data_dir: Path) -> pd.DataFrame:
    """Download the UCI xls on first run, cache it as CSV, and return the raw table."""
    csv = data_dir / "credit_default.csv"
    if not csv.exists():
        data_dir.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(URL, timeout=60) as r:
            z = zipfile.ZipFile(io.BytesIO(r.read()))
        xls = z.read(z.namelist()[0])
        pd.read_excel(io.BytesIO(xls), header=1).to_csv(csv, index=False)
    return pd.read_csv(csv)


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Rename columns and merge undocumented category codes."""
    out = df.rename(columns={"PAY_0": "PAY_1", "default payment next month": TARGET}).copy()
    out["EDUCATION"] = out["EDUCATION"].replace({0: 4, 5: 4, 6: 4})  # undocumented -> 'other'
    out["MARRIAGE"] = out["MARRIAGE"].replace({0: 3})
    return out


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Row-wise features only (no statistics from other rows, so no leakage)."""
    out = df.copy()
    pay = [f"PAY_{i}" for i in range(1, 7)]
    bill = [f"BILL_AMT{i}" for i in range(1, 7)]
    amt = [f"PAY_AMT{i}" for i in range(1, 7)]
    out["max_delay"] = out[pay].max(axis=1)
    out["n_late_months"] = (out[pay] > 0).sum(axis=1)
    out["utilisation"] = out["BILL_AMT1"] / out["LIMIT_BAL"]
    out["pay_ratio"] = out[amt].sum(axis=1) / (out[bill].clip(lower=0).sum(axis=1) + 1.0)
    return out


def prepare(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    d = add_features(clean(df))
    y = d[TARGET].astype(int)
    X = d.drop(columns=[TARGET] + [c for c in DROPPED if c in d.columns])
    return X, y


def split_three(X: pd.DataFrame, y: pd.Series, seed: int = SEED):
    """Stratified 60% train / 20% calibration / 20% test."""
    X_tr, X_rest, y_tr, y_rest = train_test_split(X, y, test_size=0.4, stratify=y, random_state=seed)
    X_cal, X_te, y_cal, y_te = train_test_split(X_rest, y_rest, test_size=0.5,
                                                stratify=y_rest, random_state=seed)
    return X_tr, X_cal, X_te, y_tr, y_cal, y_te


def make_models(seed: int = SEED, n_estimators: int = 300) -> dict:
    lgbm = dict(n_estimators=n_estimators, learning_rate=0.03, num_leaves=15,
                min_child_samples=50, subsample=0.8, subsample_freq=1,
                colsample_bytree=0.8, random_state=seed, n_jobs=2, verbose=-1)
    return {
        "Prior (dummy)": DummyClassifier(strategy="prior"),
        "Logistic regression": Pipeline([
            ("scale", StandardScaler()),
            ("clf", LogisticRegression(max_iter=2000, random_state=seed))]),
        "LightGBM": LGBMClassifier(**lgbm),
        "LightGBM (class-weighted)": LGBMClassifier(scale_pos_weight=3.5, **lgbm),
    }


def expected_calibration_error(y: np.ndarray, p: np.ndarray, bins: int = 10) -> float:
    """Weighted mean |observed rate - mean prediction| over equal-width bins."""
    idx = np.clip((p * bins).astype(int), 0, bins - 1)
    total = 0.0
    for b in range(bins):
        m = idx == b
        if m.any():
            total += m.mean() * abs(y[m].mean() - p[m].mean())
    return float(total)


def fit_isotonic(p_cal: np.ndarray, y_cal: np.ndarray) -> IsotonicRegression:
    """Isotonic calibrator fit on held-out calibration data only."""
    return IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0).fit(p_cal, y_cal)


def fit_platt(p_cal: np.ndarray, y_cal: np.ndarray) -> LogisticRegression:
    """Platt scaling on the logit of the raw score."""
    return LogisticRegression(alpha=1e-6, max_iter=1000).fit(_logit(p_cal)[:, None], y_cal)


def apply_platt(model: LogisticRegression, p: np.ndarray) -> np.ndarray:
    return model.predict_proba(_logit(p)[:, None])[:, 1]


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


# ---- lending policy -------------------------------------------------------------
def break_even_pd(gain: float, loss: float) -> float:
    """Approve when P(default) < gain / (gain + loss)."""
    return gain / (gain + loss)


def net_value(y: np.ndarray, approve: np.ndarray, gain: float, loss: float) -> float:
    """Profit: +gain per approved good customer, -loss per approved defaulter."""
    a = np.asarray(approve, dtype=bool)
    y = np.asarray(y)
    return float(gain * ((y == 0) & a).sum() - loss * ((y == 1) & a).sum())


def best_cutoff(y: np.ndarray, p: np.ndarray, gain: float, loss: float) -> float:
    """Cut-off on PD maximising net value on the supplied data (search over scores)."""
    cands = np.unique(np.quantile(p, np.linspace(0, 1, 201)))
    vals = [net_value(y, p < c, gain, loss) for c in cands]
    return float(cands[int(np.argmax(vals))])
