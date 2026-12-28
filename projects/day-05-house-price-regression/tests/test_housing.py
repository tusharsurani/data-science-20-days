import numpy as np
import pandas as pd

from housing import (TARGET, add_features, capped_share, cross_validate_models,
                     error_by_group, make_models, split)


def fake(n: int = 300) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    df = pd.DataFrame({
        "MedInc": rng.uniform(1, 10, n), "HouseAge": rng.uniform(1, 50, n),
        "AveRooms": rng.uniform(3, 8, n), "AveBedrms": rng.uniform(0.8, 1.5, n),
        "Population": rng.uniform(100, 3000, n), "AveOccup": rng.uniform(1.5, 4, n),
        "Latitude": rng.uniform(32, 42, n), "Longitude": rng.uniform(-124, -114, n),
    })
    df[TARGET] = 0.5 * df["MedInc"] + rng.normal(0, 0.3, n)
    return df


def test_features_add_columns_without_nan():
    out = add_features(fake())
    assert {"RoomsPerPerson", "BedrmRatio", "LogPopulation"} <= set(out.columns)
    assert not out.isna().any().any()


def test_split_disjoint_and_sized():
    X_tr, X_te, y_tr, y_te = split(add_features(fake()))
    assert len(X_te) == 60 and not set(X_tr.index) & set(X_te.index)


def test_models_beat_baseline_in_cv():
    X_tr, _, y_tr, _ = split(add_features(fake()))
    cv = cross_validate_models(make_models(), X_tr, y_tr, n_splits=3).set_index("model")
    assert cv.loc["Ridge", "cv_rmse_mean"] < cv.loc["Mean baseline", "cv_rmse_mean"]
    assert cv.loc["Mean baseline", "cv_r2_mean"] <= 0.01


def test_error_by_group_bias_sign():
    y = pd.Series(np.arange(100.0))
    g = error_by_group(y, y.to_numpy() + 1.0, y, q=4)
    assert np.allclose(g["bias"], 1.0) and np.allclose(g["mae"], 1.0) and g["n"].sum() == 100


def test_capped_share():
    assert capped_share(pd.Series([1.0, 5.0, 5.0, 2.0])) == 0.5
