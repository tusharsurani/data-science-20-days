"""Reproduce all results: python src/main.py  (everything is simulated, no downloads)."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from abtest import analytic_power, sample_size_per_arm, z_test
from simulate import (simulate_ci_coverage, simulate_fixed, simulate_peeking)

ROOT = Path(__file__).resolve().parents[1]
SEED = 42
BASELINE, MDE = 0.10, 0.01  # 10% baseline conversion, detect +1 percentage point
SIMS = 20_000


def main() -> None:
    rng = np.random.default_rng(SEED)
    n = sample_size_per_arm(BASELINE, MDE)

    fpr = simulate_fixed(BASELINE, 0.0, n, SIMS, rng)
    power_sim = simulate_fixed(BASELINE, MDE, n, SIMS, rng)
    power_formula = analytic_power(BASELINE, MDE, n)
    coverage = simulate_ci_coverage(BASELINE, MDE, n, SIMS, rng)

    looks_grid = [1, 2, 5, 10, 20, 50]
    peek_fpr = {k: simulate_peeking(BASELINE, 0.0, n, k, SIMS, rng) for k in looks_grid}
    peek_power = {k: simulate_peeking(BASELINE, MDE, n, k, SIMS, rng) for k in looks_grid}

    # power curve: simulated vs analytic across sample sizes
    sizes = [int(n * f) for f in (0.25, 0.5, 0.75, 1.0, 1.25, 1.5)]
    curve = [(s, simulate_fixed(BASELINE, MDE, s, 5_000, rng),
              analytic_power(BASELINE, MDE, s)) for s in sizes]

    # one worked example on a single simulated experiment
    ca = int(rng.binomial(n, BASELINE)); cb = int(rng.binomial(n, BASELINE + MDE))
    ex = z_test(ca, n, cb, n)

    metrics = {
        "data": "SIMULATED (numpy binomial draws), no real data",
        "seed": SEED, "simulations_per_scenario": SIMS,
        "baseline": BASELINE, "mde_abs": MDE, "n_per_arm": n,
        "false_positive_rate_fixed_horizon": fpr,
        "power_simulated": power_sim, "power_formula": power_formula,
        "ci_coverage": coverage,
        "peeking_false_positive_rate": {str(k): v for k, v in peek_fpr.items()},
        "peeking_power": {str(k): v for k, v in peek_power.items()},
        "power_curve": [{"n": s, "simulated": a, "analytic": b} for s, a, b in curve],
        "example_experiment": {"conv_a": ca, "conv_b": cb, **ex.__dict__},
    }
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / "metrics.json").write_text(json.dumps(metrics, indent=2))

    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].plot(looks_grid, [peek_fpr[k] for k in looks_grid], "o-", color="#c0392b")
    ax[0].axhline(0.05, ls="--", color="grey", label="nominal 5%")
    ax[0].set_xscale("log"); ax[0].set_xlabel("number of looks (stop at first p<0.05)")
    ax[0].set_ylabel("false-positive rate"); ax[0].set_title("Peeking inflates false positives (simulated, no true effect)")
    ax[0].title.set_fontsize(9); ax[0].legend()
    ax[1].plot([c[0] for c in curve], [c[1] for c in curve], "o", label="simulated")
    ax[1].plot([c[0] for c in curve], [c[2] for c in curve], "-", label="formula")
    ax[1].axhline(0.8, ls="--", color="grey"); ax[1].set_xlabel("visitors per arm")
    ax[1].set_ylabel("power"); ax[1].set_title("Power vs sample size (simulated)", fontsize=9)
    ax[1].legend(); fig.tight_layout()
    fig.savefig(ROOT / "results" / "peeking_and_power.png", dpi=130)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
