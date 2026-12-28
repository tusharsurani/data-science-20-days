"""Data loading, models, cross-validation and error analysis."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.datasets import fetch_california_housing
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import KFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

SEED = 42
TARGET = "MedHouseVal"  # units: $100,000


def load_data(data_home: Path) -> pd.DataFrame:
    """Download (first run) and return the California housing frame."""
    return fetch_california_housing(data_home=str(data_home), as_frame=True).frame


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Row-wise ratios only (no fitted statistics, so no leakage)."""
    out = df.copy()
    out["RoomsPerPerson"] = out["AveRooms"] / out["AveOccup"].clip(lower=0.5)
    out["BedrmRatio"] = out["AveBedrms"] / out["AveRooms"]
    out["LogPopulation"] = np.log1p(out["Population"])
    return out


def make_models() -> dict[str, object]:
    return {
        "Mean baseline": DummyRegressor(strategy="mean"),
        "Ridge": Pipeline([("scale", StandardScaler()), ("model", Ridge(alpha=1.0))]),
        "HistGradientBoosting": HistGradientBoostingRegressor(
            max_iter=300, learning_rate=0.1, random_state=SEED
        ),
    }


def split(df: pd.DataFrame, test_size: float = 0.2):
    X, y = df.drop(columns=[TARGET]), df[TARGET]
    return train_test_split(X, y, test_size=test_size, random_state=SEED)


def cross_validate_models(models: dict, X: pd.DataFrame, y: pd.Series, n_splits: int = 5) -> pd.DataFrame:
    """K-fold CV on the training data only; scalers are refit inside each fold."""
    cv = KFold(n_splits=n_splits, shuffle=True, random_state=SEED)
    rows = []
    for name, model in models.items():
        r = cross_validate(
            model, X, y, cv=cv,
            scoring={"rmse": "neg_root_mean_squared_error", "mae": "neg_mean_absolute_error", "r2": "r2"},
        )
        rows.append({
            "model": name,
            "cv_rmse_mean": -r["test_rmse"].mean(), "cv_rmse_std": r["test_rmse"].std(),
            "cv_mae_mean": -r["test_mae"].mean(), "cv_r2_mean": r["test_r2"].mean(),
        })
    return pd.DataFrame(rows)


def test_scores(model, X_tr, y_tr, X_te, y_te) -> tuple[dict[str, float], np.ndarray]:
    model.fit(X_tr, y_tr)
    pred = model.predict(X_te)
    return {
        "rmse": float(root_mean_squared_error(y_te, pred)),
        "mae": float(mean_absolute_error(y_te, pred)),
        "r2": float(r2_score(y_te, pred)),
    }, pred


def error_by_group(y_true: pd.Series, pred: np.ndarray, groups: pd.Series, q: int = 5) -> pd.DataFrame:
    """MAE and mean signed error (pred - true) per quantile bin of `groups`."""
    bins = pd.qcut(groups, q=q, duplicates="drop")
    d = pd.DataFrame({"bin": bins, "err": pred - y_true.to_numpy(), "abs": np.abs(pred - y_true.to_numpy())})
    g = d.groupby("bin", observed=True).agg(n=("err", "size"), mae=("abs", "mean"), bias=("err", "mean"))
    return g.reset_index()


def capped_share(y: pd.Series, cap: float = 5.0) -> float:
    return float((y >= cap - 1e-9).mean())
