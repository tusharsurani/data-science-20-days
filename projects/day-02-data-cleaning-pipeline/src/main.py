"""Clean the raw Titanic table, write a before/after report, chart and metrics."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from cleaning import clean, redundant_pairs_agree, validate
from data import load_raw
from report import compare, quality_report

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"


def consistency_checks(raw: pd.DataFrame) -> dict:
    """Checks on the raw data that justify drop/keep decisions."""
    age_known = raw["age"].notna()
    return {
        "redundant_columns_one_to_one": redundant_pairs_agree(raw),
        "alone_matches_family_size": bool(
            (raw["alone"] == ((raw["sibsp"] + raw["parch"]) == 0)).all()),
        "adult_male_rows_disagreeing_with_age16_rule": int(
            (raw["adult_male"] != ((raw["sex"] == "male") & (raw["age"] >= 16))).sum()),
        "of_which_age_missing": int(
            ((raw["adult_male"] != ((raw["sex"] == "male") & (raw["age"] >= 16)))
             & ~age_known).sum()),
        "zero_fare_rows": int((raw["fare"] == 0).sum()),
        "survival_rate_age_missing": round(float(raw.loc[~age_known, "survived"].mean()), 3),
        "survival_rate_age_known": round(float(raw.loc[age_known, "survived"].mean()), 3),
        "survival_rate_deck_missing": round(float(raw.loc[raw.deck.isna(), "survived"].mean()), 3),
        "survival_rate_deck_known": round(float(raw.loc[raw.deck.notna(), "survived"].mean()), 3),
    }


def chart(raw: pd.DataFrame, cleaned: pd.DataFrame) -> None:
    cols = list(raw.columns)
    before = raw.isna().sum().reindex(cols)
    after = cleaned.isna().sum().reindex(cols).fillna(0)
    show = before[before > 0].index
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    ax = axes[0]
    x = range(len(show))
    ax.bar([i - 0.2 for i in x], before[show], 0.4, label="before", color="#4c78a8")
    ax.bar([i + 0.2 for i in x], after[show], 0.4, label="after", color="#54a24b")
    ax.set_xticks(list(x), list(show))
    ax.set(ylabel="Missing values", title="Missing values per column")
    ax.legend(frameon=False)
    ax2 = axes[1]
    ax2.hist([raw["age"].dropna(), cleaned["age"]], bins=20,
             label=["raw (known only)", "cleaned (imputed)"], color=["#4c78a8", "#e45756"])
    ax2.set(xlabel="Age", ylabel="Passengers", title="Age distribution")
    ax2.legend(frameon=False)
    for a in axes:
        a.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(RESULTS / "quality_before_after.png", dpi=130)
    plt.close(fig)


def main() -> None:
    RESULTS.mkdir(exist_ok=True)
    raw = load_raw()
    cleaned = clean(raw)
    b, a = quality_report(raw), quality_report(cleaned)
    metrics = {
        "before": b, "after": a,
        "checks": consistency_checks(raw),
        "validation_after": validate(cleaned),
        "age_median_overall_raw": float(raw["age"].median()),
        "age_median_overall_cleaned": float(cleaned["age"].median()),
        "age_std_raw": round(float(raw["age"].std()), 2),
        "age_std_cleaned": round(float(cleaned["age"].std()), 2),
    }
    (RESULTS / "metrics.json").write_text(json.dumps(metrics, indent=2))
    cleaned.to_csv(ROOT / "data" / "titanic_clean.csv", index=False)
    chart(raw, cleaned)
    print(compare(b, a))
    print(json.dumps(metrics["checks"], indent=2))


if __name__ == "__main__":
    main()
