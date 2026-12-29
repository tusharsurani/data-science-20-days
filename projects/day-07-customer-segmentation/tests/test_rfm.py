import numpy as np
import pandas as pd
import pytest

from rfm import (RFM_COLS, build_rfm, clean, fit_kmeans, name_segments, predict,
                 quantile_rfm_segments, seed_stability, subsample_stability, transform)


def raw_fixture() -> pd.DataFrame:
    t = pd.Timestamp("2011-01-01")
    rows = [
        # Invoice, StockCode, Quantity, InvoiceDate, Price, Customer ID
        ("1", "10001", 2, t, 5.0, 1.0),
        ("1", "10001", 2, t, 5.0, 1.0),                              # exact duplicate
        ("2", "10002", 1, t + pd.Timedelta(days=10), 10.0, 1.0),
        ("3", "10003", 1, t, 3.0, None),                            # no customer
        ("C4", "10001", -1, t, 5.0, 1.0),                           # cancellation
        ("5", "POST", 1, t, 20.0, 1.0),                             # non-product
        ("6", "10004", 3, t + pd.Timedelta(days=5), 2.0, 2.0),
        ("7", "10005", 1, t, 0.0, 2.0),                             # zero price
    ]
    df = pd.DataFrame(rows, columns=["Invoice", "StockCode", "Quantity", "InvoiceDate", "Price", "Customer ID"])
    df["Description"] = "x"
    df["Country"] = "UK"
    return df


def test_clean_removes_bad_rows():
    df, audit = clean(raw_fixture())
    assert sorted(df["Invoice"]) == ["1", "2", "6"]
    assert audit["raw_rows"] == 8 and audit["after_non_product_codes"] == 3


def test_build_rfm_values_and_no_future_rows():
    df, _ = clean(raw_fixture())
    snap = pd.Timestamp("2011-01-20")
    rfm = build_rfm(df, snap)
    assert rfm.loc[1, "frequency"] == 2
    assert rfm.loc[1, "monetary"] == pytest.approx(20.0)
    assert rfm.loc[1, "recency"] == pytest.approx(9.0)  # last order 2011-01-11
    early = build_rfm(df, pd.Timestamp("2011-01-08"))     # rows after snapshot excluded
    assert early.loc[1, "frequency"] == 1 and 2 in early.index


def synthetic_rfm(n: int = 300, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    a = pd.DataFrame({"recency": rng.uniform(1, 20, n), "frequency": rng.integers(10, 30, n),
                      "monetary": rng.uniform(5000, 9000, n)})
    b = pd.DataFrame({"recency": rng.uniform(300, 400, n), "frequency": rng.integers(1, 3, n),
                      "monetary": rng.uniform(50, 200, n)})
    return pd.concat([a, b], ignore_index=True)


def test_kmeans_recovers_two_obvious_groups_and_is_stable():
    rfm = synthetic_rfm()
    km, sc = fit_kmeans(rfm, 2)
    lab = predict(km, sc, rfm)
    assert len(set(lab[:300])) == 1 and len(set(lab[300:])) == 1 and lab[0] != lab[-1]
    assert min(seed_stability(rfm, 2, lab, n=3)) > 0.99
    assert min(subsample_stability(rfm, 2, lab, n=3)) > 0.99


def test_scaler_reused_not_refit():
    rfm = synthetic_rfm()
    _, sc = transform(rfm.iloc[:100])
    Z, sc2 = transform(rfm, sc)
    assert sc2 is sc  # statistics come from the training part only


def test_names_and_baseline_segments():
    rfm = synthetic_rfm()
    lab = np.array([0] * 300 + [1] * 300)
    names = name_segments(rfm, lab)
    assert names[0] == "Champions" and names[1] == "Lapsed low spenders"
    base = quantile_rfm_segments(rfm)
    assert set(base) <= {0, 1, 2} and base.iloc[0] > base.iloc[-1]
