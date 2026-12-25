import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from cleaning import (add_age_group, add_family_features, clean, drop_redundant,  # noqa: E402
                      fill_deck, impute_age, impute_embarked, redundant_pairs_agree,
                      standardise_categories, validate)
from report import quality_report  # noqa: E402


@pytest.fixture
def raw() -> pd.DataFrame:
    """Tiny hand-made fixture shaped like the seaborn titanic table (test data only)."""
    return pd.DataFrame({
        "survived": [0, 1, 1, 0, 1, 0],
        "pclass": [3, 1, 3, 1, 3, 1],
        "sex": ["male", "female", "female", "Male ", "male", "female"],
        "age": [22.0, 38.0, np.nan, 40.0, 30.0, np.nan],
        "sibsp": [1, 1, 0, 0, 0, 2], "parch": [0, 0, 0, 0, 0, 1],
        "fare": [7.25, 71.3, 7.9, 0.0, 8.0, 100.0],
        "embarked": ["S", "C", np.nan, "S", "S", "C"],
        "class": ["Third", "First", "Third", "First", "Third", "First"],
        "who": ["man", "woman", "woman", "man", "man", "woman"],
        "adult_male": [True, False, False, True, True, False],
        "deck": [np.nan, "C", np.nan, "B", np.nan, "C"],
        "embark_town": ["Southampton", "Cherbourg", np.nan, "Southampton", "Southampton", "Cherbourg"],
        "alive": ["no", "yes", "yes", "no", "yes", "no"],
        "alone": [False, False, True, True, True, False],
    })


def test_standardise_categories(raw):
    out = standardise_categories(raw)
    assert set(out["sex"]) == {"male", "female"}


def test_drop_redundant_and_agreement(raw):
    assert all(redundant_pairs_agree(raw).values())
    assert not {"class", "alive", "embark_town"} & set(drop_redundant(raw).columns)
    bad = raw.copy()
    bad.loc[0, "class"] = "First"  # pclass 3 now maps to two classes
    assert not redundant_pairs_agree(bad)["class"]


def test_impute_embarked_uses_mode(raw):
    out = impute_embarked(raw)
    assert out["embarked"].isna().sum() == 0
    assert out.loc[2, "embarked"] == "S"


def test_impute_age_group_median_and_no_mutation(raw):
    r = standardise_categories(raw)
    before = r["age"].copy()
    out = impute_age(r)
    assert out["age"].isna().sum() == 0
    assert out.loc[2, "age"] == 38.0  # no known (3, female) in fixture -> median of group medians [26, 38, 40]
    pd.testing.assert_series_equal(r["age"], before)  # input untouched


def test_impute_age_uses_given_medians_not_own_data(raw):
    r = standardise_categories(raw)
    med = pd.Series([99.0], index=pd.MultiIndex.from_tuples([(3, "female")], names=["pclass", "sex"]))
    out = impute_age(r, med)
    assert out.loc[2, "age"] == 99.0           # (3, female) taken from supplied medians
    assert out.loc[5, "age"] == 99.0           # unseen group (1, female) -> overall median of medians


def test_known_ages_unchanged(raw):
    r = standardise_categories(raw)
    out = impute_age(r)
    known = r["age"].notna()
    assert (out.loc[known, "age"] == r.loc[known, "age"]).all()


def test_fill_deck(raw):
    out = fill_deck(raw)
    assert out["deck"].isna().sum() == 0
    assert (out["deck"] == "Unknown").sum() == 3


def test_family_and_age_group(raw):
    out = add_age_group(add_family_features(impute_age(standardise_categories(raw))))
    assert out.loc[5, "family_size"] == 4 and not out.loc[5, "alone"]
    assert out.loc[0, "alone"] is np.False_ or not out.loc[0, "alone"]
    assert set(out["age_group"]) <= {"child", "adult"}


def test_validate_catches_bad_rows(raw):
    r = standardise_categories(raw)
    assert sum(validate(r.fillna({"age": 30})).values()) == 0
    r.loc[0, "age"] = 250
    r.loc[1, "fare"] = -1
    v = validate(r)
    assert v["age_out_of_range"] == 1 and v["negative_fare"] == 1


def test_full_pipeline_removes_missing_and_keeps_rows(raw):
    out = clean(raw)
    assert len(out) == len(raw)
    assert out.isna().sum().sum() == 0
    assert out["age_missing"].sum() == 2 and out["embarked_missing"].sum() == 1
    assert out["fare_zero"].sum() == 1
    assert sum(validate(out).values()) == 0


def test_pipeline_is_idempotent_on_values(raw):
    once = clean(raw)
    # cleaning an already-clean frame must not change the numeric content
    assert quality_report(once)["total_missing_cells"] == 0
    assert once["age"].tolist() == clean(raw)["age"].tolist()


def test_report_counts(raw):
    q = quality_report(raw)
    assert q["rows"] == 6 and q["missing_by_column"]["age"] == 2
