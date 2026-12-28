import numpy as np
import pandas as pd
from sklearn.base import clone

from bank import (CATEGORICAL, best_threshold, chronological_split, random_split, make_models, net_value,
                  prepare)


def fixture(n: int = 300, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({
        "age": rng.integers(18, 80, n), "balance": rng.integers(-500, 5000, n),
        "day": rng.integers(1, 29, n), "duration": rng.integers(5, 800, n),
        "campaign": rng.integers(1, 10, n),
        "pdays": rng.choice([-1, -1, 10, 90], n), "previous": rng.integers(0, 4, n),
    })
    for c in CATEGORICAL:
        df[c] = rng.choice(["a", "b", "c"], n)
    df["y"] = np.where(rng.random(n) < 0.15 + 0.2 * (df["previous"] > 0), "yes", "no")
    return df


def test_duration_dropped_and_target_binary():
    X, y = prepare(fixture())
    assert "duration" not in X and "y" not in X
    assert set(y.unique()) <= {0, 1}
    assert "duration" in prepare(fixture(), drop_duration=False)[0]


def test_pdays_flag():
    X, _ = prepare(fixture())
    assert ((X["pdays"] == 0) == (X["pdays_contacted_before"] == 0)).all()


def test_split_is_chronological():
    X, y = prepare(fixture())
    X_tr, X_te, _, _ = chronological_split(X, y, 0.2)
    assert len(X_te) == 60 and X_tr.index.max() < X_te.index.min()


def test_net_value_arithmetic():
    y = np.array([1, 0, 1, 0])
    p = np.array([0.9, 0.8, 0.2, 0.1])
    # call first two: 1 sale (20) - 2 calls (2)
    assert net_value(y, p, 0.5, 1.0, 20.0) == 18.0
    assert net_value(y, p, 0.99, 1.0, 20.0) == 0.0


def test_best_threshold_matches_break_even_for_calibrated_scores():
    rng = np.random.default_rng(1)
    p = rng.random(200_000)
    y = (rng.random(p.size) < p).astype(int)  # perfectly calibrated
    thr, _ = best_threshold(y, p, 1.0, 10.0)
    assert abs(thr - 0.1) < 0.03


def test_models_fit_and_beat_nothing_leaky():
    X, y = prepare(fixture(400))
    for name, m in make_models(list(X.columns)).items():
        proba = clone(m).fit(X, y).predict_proba(X)[:, 1]
        assert proba.shape == (len(X),) and ((0 <= proba) & (proba <= 1)).all()


def test_unseen_category_does_not_crash():
    X, y = prepare(fixture(400))
    m = clone(make_models(list(X.columns))["Logistic regression"]).fit(X, y)
    X2 = X.head(5).copy()
    X2["job"] = "never-seen"
    assert m.predict_proba(X2).shape == (5, 2)


def test_random_split_is_stratified_and_disjoint():
    X, y = prepare(fixture(500))
    X_tr, X_te, y_tr, y_te = random_split(X, y)
    assert not set(X_tr.index) & set(X_te.index)
    assert abs(y_tr.mean() - y_te.mean()) < 0.01
