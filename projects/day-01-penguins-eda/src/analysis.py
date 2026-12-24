"""Pure analysis functions for the penguins EDA (no I/O, easy to test)."""
from __future__ import annotations

import numpy as np
import pandas as pd

NUMERIC = ["bill_length_mm", "bill_depth_mm", "flipper_length_mm", "body_mass_g"]


def missing_summary(df: pd.DataFrame) -> dict[str, int]:
    """Count of missing values per column that has any."""
    counts = df.isna().sum()
    return {k: int(v) for k, v in counts.items() if v > 0}


def species_mass_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Mean, median, std and n of body mass per species (missing rows dropped)."""
    return (df.dropna(subset=["body_mass_g"]).groupby("species")["body_mass_g"]
            .agg(["count", "mean", "median", "std"]).round(1))


def pooled_vs_within_corr(df: pd.DataFrame, x: str, y: str) -> dict[str, float]:
    """Pearson r on all rows, and per species. Shows Simpson's-paradox effects."""
    d = df.dropna(subset=[x, y])
    out = {"pooled": float(d[x].corr(d[y]))}
    for sp, g in d.groupby("species"):
        out[str(sp)] = float(g[x].corr(g[y]))
    return out


def dimorphism_ratio(df: pd.DataFrame, n_boot: int = 2000, seed: int = 0) -> pd.DataFrame:
    """Male/female mean body-mass ratio per species with a bootstrap 95% interval."""
    rng = np.random.default_rng(seed)
    rows = []
    d = df.dropna(subset=["sex", "body_mass_g"])
    sex = d["sex"].str.lower()  # source data uses MALE / FEMALE
    for sp, g in d.groupby("species"):
        m = g.loc[sex[g.index] == "male", "body_mass_g"].to_numpy()
        f = g.loc[sex[g.index] == "female", "body_mass_g"].to_numpy()
        if len(m) == 0 or len(f) == 0:
            raise ValueError(f"No male or female rows for species {sp}; check sex labels")
        ratios = [rng.choice(m, len(m)).mean() / rng.choice(f, len(f)).mean()
                  for _ in range(n_boot)]
        lo, hi = np.percentile(ratios, [2.5, 97.5])
        rows.append({"species": sp, "ratio": m.mean() / f.mean(),
                     "ci_low": lo, "ci_high": hi, "n_male": len(m), "n_female": len(f)})
    return pd.DataFrame(rows)


def island_species_counts(df: pd.DataFrame) -> pd.DataFrame:
    """Island x species count table."""
    return pd.crosstab(df["island"], df["species"])


def nearest_centroid_accuracy(df: pd.DataFrame, cols: list[str]) -> float:
    """Simple check: classify species by nearest species mean in z-scored space.

    In-sample on purpose: it only measures how separable the groups look, not
    how well a model would generalise.
    """
    d = df.dropna(subset=cols + ["species"])
    z = (d[cols] - d[cols].mean()) / d[cols].std()
    cent = z.groupby(d["species"]).mean()
    dist = np.stack([((z - cent.loc[s]) ** 2).sum(axis=1) for s in cent.index], axis=1)
    pred = cent.index.to_numpy()[dist.argmin(axis=1)]
    return float((pred == d["species"].to_numpy()).mean())
