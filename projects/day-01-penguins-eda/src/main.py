"""Run the five analyses, save charts to results/ and numbers to metrics.json."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from analysis import (dimorphism_ratio, island_species_counts, missing_summary,
                      nearest_centroid_accuracy, pooled_vs_within_corr,
                      species_mass_summary)
from data import load_penguins

RESULTS = Path(__file__).resolve().parents[1] / "results"
COLORS = {"Adelie": "#4c78a8", "Chinstrap": "#e45756", "Gentoo": "#54a24b"}


def _style(ax: plt.Axes) -> None:
    ax.spines[["top", "right"]].set_visible(False)


def q1_mass(df: pd.DataFrame) -> dict:
    fig, ax = plt.subplots(figsize=(6, 4))
    sp = list(COLORS)
    data = [df.loc[df.species == s, "body_mass_g"].dropna() for s in sp]
    ax.boxplot(data, tick_labels=sp, showfliers=False, widths=0.5)
    rng = np.random.default_rng(0)
    for i, (s, d) in enumerate(zip(sp, data), 1):
        ax.scatter(i + rng.uniform(-0.15, 0.15, len(d)), d, s=8, alpha=0.5, color=COLORS[s])
    ax.set(ylabel="Body mass (g)", title="Q1: Gentoo are ~1 kg heavier than the other two")
    _style(ax)
    fig.tight_layout(); fig.savefig(RESULTS / "q1_mass_by_species.png", dpi=130); plt.close(fig)
    return species_mass_summary(df).to_dict(orient="index")


def _scatter(df: pd.DataFrame, x: str, y: str, name: str, title: str) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharex=True, sharey=True)
    d = df.dropna(subset=[x, y])
    axes[0].scatter(d[x], d[y], s=10, color="#777777", alpha=0.6)
    axes[0].set_title(f"All species pooled (r = {d[x].corr(d[y]):.2f})")
    for s, g in d.groupby("species"):
        axes[1].scatter(g[x], g[y], s=10, alpha=0.6, color=COLORS[s], label=s)
    axes[1].set_title("Coloured by species"); axes[1].legend(frameon=False)
    for ax in axes:
        ax.set_xlabel(x); _style(ax)
    axes[0].set_ylabel(y)
    fig.suptitle(title); fig.tight_layout(); fig.savefig(RESULTS / name, dpi=130); plt.close(fig)


def q4_dimorphism(df: pd.DataFrame) -> list[dict]:
    r = dimorphism_ratio(df)
    fig, ax = plt.subplots(figsize=(6, 3.5))
    ax.errorbar(r["ratio"], range(len(r)),
                xerr=[r["ratio"] - r["ci_low"], r["ci_high"] - r["ratio"]],
                fmt="o", color="#333333", capsize=4)
    ax.axvline(1, color="#999999", ls="--")
    ax.set_yticks(range(len(r)), r["species"])
    ax.set(xlabel="Male / female mean body mass (bootstrap 95% interval)",
           title="Q4: Males are heavier in every species")
    _style(ax); fig.tight_layout(); fig.savefig(RESULTS / "q4_dimorphism.png", dpi=130)
    plt.close(fig)
    return r.round(3).to_dict(orient="records")


def q5_islands(df: pd.DataFrame) -> dict:
    t = island_species_counts(df)
    fig, ax = plt.subplots(figsize=(6, 4))
    bottom = np.zeros(len(t))
    for s in t.columns:
        ax.bar(t.index, t[s], bottom=bottom, color=COLORS[s], label=s)
        bottom += t[s].to_numpy()
    ax.set(ylabel="Penguins", title="Q5: Island and species are tangled together")
    ax.legend(frameon=False); _style(ax)
    fig.tight_layout(); fig.savefig(RESULTS / "q5_island_species.png", dpi=130); plt.close(fig)
    return {i: {s: int(v) for s, v in row.items()} for i, row in t.iterrows()}


def main() -> None:
    RESULTS.mkdir(exist_ok=True)
    df = load_penguins()
    m: dict = {"n_rows": len(df), "missing": missing_summary(df)}
    m["q1_mass_by_species"] = q1_mass(df)
    _scatter(df, "flipper_length_mm", "body_mass_g", "q2_flipper_mass.png",
             "Q2: Flipper length vs body mass")
    m["q2_flipper_mass_corr"] = pooled_vs_within_corr(df, "flipper_length_mm", "body_mass_g")
    _scatter(df, "bill_length_mm", "bill_depth_mm", "q3_bill_simpson.png",
             "Q3: Bill length vs bill depth")
    m["q3_bill_corr"] = pooled_vs_within_corr(df, "bill_length_mm", "bill_depth_mm")
    m["q3_species_accuracy_bill_only"] = nearest_centroid_accuracy(
        df, ["bill_length_mm", "bill_depth_mm"])
    m["q4_dimorphism"] = q4_dimorphism(df)
    m["q5_island_species"] = q5_islands(df)
    (RESULTS / "metrics.json").write_text(json.dumps(m, indent=2))
    print(json.dumps(m, indent=2))


if __name__ == "__main__":
    main()
