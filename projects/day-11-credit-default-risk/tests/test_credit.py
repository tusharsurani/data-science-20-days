import numpy as np
import pandas as pd
import pytest

from credit import (add_features, apply_platt, best_cutoff, break_even_pd, clean,
                    expected_calibration_error, fit_isotonic, fit_platt, make_models,
                    net_value, prepare, split_three)


def fake_raw(n: int = 400, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    d = {"ID": np.arange(n), "LIMIT_BAL": rng.integers(10_000, 500_000, n),
         "SEX": rng.integers(1, 3, n), "EDUCATION": rng.integers(0, 7, n),
         "MARRIAGE": rng.integers(0, 4, n), "AGE": rng.integers(21, 70, n)}
    for i, c in enumerate(["PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"]):
        d[c] = rng.integers(-2, 4, n)
    for i in range(1, 7):
        d[f"BILL_AMT{i}"] = rng.integers(0, 200_000, n)
        d[f"PAY_AMT{i}"] = rng.integers(0, 20_000, n)
    d["default payment next month"] = (d["PAY_0"] + rng.normal(0, 1, n) > 1.5).astype(int)
    return pd.DataFrame(d)


def test_clean_merges_undocumented_codes():
    c = clean(fake_raw())
    assert set(c["EDUCATION"]) <= {1, 2, 3, 4}
    assert set(c["MARRIAGE"]) <= {1, 2, 3}
    assert "PAY_1" in c and "default" in c


def test_prepare_excludes_id_sex_and_target():
    X, y = prepare(fake_raw())
    assert not {"ID", "SEX", "default"} & set(X.columns)
    assert set(y.unique()) <= {0, 1} and len(X) == len(y)


def test_features_are_row_wise():
    df = clean(fake_raw())
    full = add_features(df)
    part = add_features(df.iloc[:10])
    pd.testing.assert_frame_equal(full.iloc[:10].reset_index(drop=True), part.reset_index(drop=True))


def test_split_is_disjoint_and_stratified():
    X, y = prepare(fake_raw(1000))
    parts = split_three(X, y)
    idx = [set(p.index) for p in parts[:3]]
    assert not (idx[0] & idx[1] or idx[0] & idx[2] or idx[1] & idx[2])
    assert sum(len(i) for i in idx) == len(X)
    rates = [p.mean() for p in parts[3:]]
    assert max(rates) - min(rates) < 0.02


def test_break_even_and_net_value():
    assert break_even_pd(1, 4) == pytest.approx(0.2)
    y = np.array([0, 0, 1, 1])
    assert net_value(y, np.array([1, 1, 1, 0]), gain=1, loss=5) == -3
    assert net_value(y, np.zeros(4, bool), 1, 5) == 0


def test_best_cutoff_beats_approve_all_when_signal_exists():
    rng = np.random.default_rng(1)
    p = rng.uniform(0, 1, 3000)
    y = (rng.uniform(0, 1, 3000) < p).astype(int)
    c = best_cutoff(y, p, 1.0, 5.0)
    assert net_value(y, p < c, 1, 5) > net_value(y, np.ones(len(y), bool), 1, 5)
    assert c < 0.5


def test_ece_zero_for_perfect_and_large_for_overconfident():
    y = np.array([0] * 50 + [1] * 50)
    assert expected_calibration_error(y, np.full(100, 0.5)) == pytest.approx(0.0)
    assert expected_calibration_error(y, np.full(100, 0.95)) > 0.4


def test_calibrators_fix_a_distorted_score():
    rng = np.random.default_rng(2)
    true_p = rng.uniform(0.02, 0.6, 6000)
    y = (rng.uniform(size=6000) < true_p).astype(int)
    distorted = np.clip(true_p * 1.0 + 0.3, 0, 1)  # systematic over-prediction
    half = 3000
    before = expected_calibration_error(y[half:], distorted[half:])
    iso = fit_isotonic(distorted[:half], y[:half])
    platt = fit_platt(distorted[:half], y[:half])
    assert expected_calibration_error(y[half:], iso.predict(distorted[half:])) < before / 3
    assert expected_calibration_error(y[half:], apply_platt(platt, distorted[half:])) < before / 3


def test_models_train_end_to_end_on_small_data():
    X, y = prepare(fake_raw(600))
    Xtr, Xcal, Xte, ytr, ycal, yte = split_three(X, y)
    models = make_models(n_estimators=20)
    for name in ["Logistic regression", "LightGBM"]:
        p = models[name].fit(Xtr, ytr).predict_proba(Xte)[:, 1]
        assert p.shape == (len(Xte),) and ((p >= 0) & (p <= 1)).all()
