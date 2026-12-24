import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from analysis import (dimorphism_ratio, island_species_counts, missing_summary,  # noqa: E402
                      nearest_centroid_accuracy, pooled_vs_within_corr,
                      species_mass_summary)


@pytest.fixture
def df() -> pd.DataFrame:
    rng = np.random.default_rng(1)
    rows = []
    for sp, base, isl in [("A", 3000, "X"), ("B", 5000, "Y")]:
        for sex, bump in [("Male", 400), ("Female", 0)]:
            for _ in range(20):
                rows.append({"species": sp, "island": isl, "sex": sex,
                             "body_mass_g": base + bump + rng.normal(0, 50),
                             "bill_length_mm": base / 100 + rng.normal(0, 1),
                             "bill_depth_mm": 20 - base / 500 + rng.normal(0, 1)})
    d = pd.DataFrame(rows)
    d.loc[0, "body_mass_g"] = np.nan
    return d


def test_missing_summary(df):
    assert missing_summary(df) == {"body_mass_g": 1}


def test_mass_summary_drops_missing(df):
    s = species_mass_summary(df)
    assert s.loc["A", "count"] == 39 and s.loc["B", "count"] == 40


def test_simpson_pooled_differs_from_within():
    # Within each group x and y rise together; between groups they fall.
    rng = np.random.default_rng(0)
    parts = []
    for sp, off in [("A", 0), ("B", 10)]:
        x = rng.normal(off, 1, 50)
        parts.append(pd.DataFrame({"species": sp, "x": x,
                                   "y": (x - off) - 3 * off + rng.normal(0, .3, 50)}))
    r = pooled_vs_within_corr(pd.concat(parts), "x", "y")
    assert r["pooled"] < 0 < r["A"] and r["B"] > 0


def test_dimorphism_ratio_and_interval(df):
    r = dimorphism_ratio(df, n_boot=200).set_index("species")
    assert (r["ratio"] > 1).all()
    assert (r["ci_low"] <= r["ratio"]).all() and (r["ratio"] <= r["ci_high"]).all()
    assert r.loc["A", "n_male"] == 19 or r.loc["A", "n_male"] == 20


def test_dimorphism_accepts_uppercase_labels(df):
    up = df.assign(sex=df["sex"].str.upper())
    assert (dimorphism_ratio(up, n_boot=50)["ratio"] > 1).all()


def test_dimorphism_raises_on_unknown_labels(df):
    with pytest.raises(ValueError):
        dimorphism_ratio(df.assign(sex="?"), n_boot=10)


def test_island_counts(df):
    t = island_species_counts(df)
    assert t.loc["X", "A"] == 40 and t.loc["X", "B"] == 0


def test_nearest_centroid_separable(df):
    assert nearest_centroid_accuracy(df, ["bill_length_mm"]) > 0.9
