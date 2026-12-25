"""Small, single-purpose cleaning functions. Each takes and returns a DataFrame
(never mutating its input) so they can be tested and re-ordered independently."""
from __future__ import annotations

import pandas as pd

# Columns that only restate another column (verified by `redundant_pairs_agree`).
REDUNDANT = {"class": "pclass", "alive": "survived", "embark_town": "embarked"}
# Columns derived from age/sex/family size by the seaborn authors, not raw data.
DERIVED = ["who", "adult_male", "alone"]


def redundant_pairs_agree(df: pd.DataFrame) -> dict[str, bool]:
    """Check each redundant column maps one-to-one onto its source column
    (ignoring rows where either is missing)."""
    out = {}
    for dup, src in REDUNDANT.items():
        pair = df[[dup, src]].dropna().drop_duplicates()
        out[dup] = bool(pair[dup].is_unique and pair[src].is_unique)
    return out


def drop_redundant(df: pd.DataFrame) -> pd.DataFrame:
    """Drop columns that duplicate another column."""
    return df.drop(columns=[c for c in REDUNDANT if c in df.columns])


def drop_derived(df: pd.DataFrame) -> pd.DataFrame:
    """Drop columns derived from other columns; they are rebuilt where needed."""
    return df.drop(columns=[c for c in DERIVED if c in df.columns])


def add_missing_flag(df: pd.DataFrame, col: str) -> pd.DataFrame:
    """Add `<col>_missing` (bool) so imputation does not hide the missingness."""
    out = df.copy()
    out[f"{col}_missing"] = out[col].isna()
    return out


def impute_embarked(df: pd.DataFrame) -> pd.DataFrame:
    """Fill the few missing ports with the most common one (mode)."""
    out = df.copy()
    out["embarked"] = out["embarked"].fillna(out["embarked"].mode().iloc[0])
    return out


def group_medians(df: pd.DataFrame, col: str, by: list[str]) -> pd.Series:
    """Median of `col` per group (the fitted 'statistics' for imputation)."""
    return df.groupby(by)[col].median()


def impute_age(df: pd.DataFrame, medians: pd.Series | None = None,
               by: tuple[str, str] = ("pclass", "sex")) -> pd.DataFrame:
    """Fill missing age with the median of the passenger's (pclass, sex) group.
    Pass `medians` fitted on training data to avoid leakage when splitting later;
    groups unseen in `medians` fall back to the overall median."""
    out = df.copy()
    by_l = list(by)
    if medians is None:
        medians = group_medians(out, "age", by_l)
    overall = float(medians.median())
    keys = pd.MultiIndex.from_frame(out[by_l])
    fill = pd.Series(medians.reindex(keys).to_numpy(), index=out.index).fillna(overall)
    out["age"] = out["age"].fillna(fill)
    return out


def fill_deck(df: pd.DataFrame) -> pd.DataFrame:
    """Missing deck means 'no cabin recorded', not 'unknown value to guess'.
    Make that an explicit category."""
    out = df.copy()
    out["deck"] = out["deck"].astype("object").fillna("Unknown")
    return out


def flag_zero_fare(df: pd.DataFrame) -> pd.DataFrame:
    """Fare of exactly 0 is kept (crew/guests/data gaps are indistinguishable)
    but flagged so downstream users can decide."""
    out = df.copy()
    out["fare_zero"] = out["fare"].eq(0)
    return out


def add_family_features(df: pd.DataFrame) -> pd.DataFrame:
    """Rebuild family size and 'alone' from sibsp/parch."""
    out = df.copy()
    out["family_size"] = out["sibsp"] + out["parch"] + 1
    out["alone"] = out["family_size"].eq(1)
    return out


def add_age_group(df: pd.DataFrame) -> pd.DataFrame:
    """Child (<16) vs adult, from the cleaned age."""
    out = df.copy()
    out["age_group"] = pd.cut(out["age"], [-1, 15.999, 200], labels=["child", "adult"]).astype(str)
    return out


def standardise_categories(df: pd.DataFrame) -> pd.DataFrame:
    """Strip/lower-case text columns so 'Male ' and 'male' cannot diverge."""
    out = df.copy()
    for c in ("sex", "embarked"):
        out[c] = out[c].astype("string").str.strip()
    out["sex"] = out["sex"].str.lower()
    out["embarked"] = out["embarked"].str.upper()
    return out


def validate(df: pd.DataFrame) -> dict[str, int]:
    """Count rule violations in a table. Zero everywhere means it passes."""
    return {
        "age_out_of_range": int(((df["age"] < 0) | (df["age"] > 120)).sum()),
        "negative_fare": int((df["fare"] < 0).sum()),
        "bad_survived": int((~df["survived"].isin([0, 1])).sum()),
        "bad_pclass": int((~df["pclass"].isin([1, 2, 3])).sum()),
        "bad_sex": int((~df["sex"].isin(["male", "female"])).sum()),
    }


def clean(df: pd.DataFrame, medians: pd.Series | None = None) -> pd.DataFrame:
    """Full pipeline in a fixed order."""
    out = standardise_categories(df)
    out = drop_redundant(out)
    out = drop_derived(out)
    out = add_missing_flag(out, "age")
    out = add_missing_flag(out, "embarked")
    out = impute_embarked(out)
    out = impute_age(out, medians)
    out = fill_deck(out)
    out = flag_zero_fare(out)
    out = add_family_features(out)
    out = add_age_group(out)
    return out.reset_index(drop=True)
