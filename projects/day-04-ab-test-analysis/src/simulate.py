"""Monte-Carlo experiments. All data here is SIMULATED from known true rates."""
from __future__ import annotations

import numpy as np

from abtest import z_pvalues


def _interval(rng: np.random.Generator, p: float, k: int, sims: int,
              batch: int) -> np.ndarray:
    return rng.binomial(batch, p, size=(sims, k))


def simulate_fixed(baseline: float, true_lift: float, n_per_arm: int, sims: int,
                   rng: np.random.Generator, alpha: float = 0.05) -> float:
    """Fraction of simulated experiments with p < alpha (FPR if lift=0, else power)."""
    a = rng.binomial(n_per_arm, baseline, sims)
    b = rng.binomial(n_per_arm, baseline + true_lift, sims)
    return float(np.mean(z_pvalues(a, n_per_arm, b, n_per_arm) < alpha))


def simulate_peeking(baseline: float, true_lift: float, n_per_arm: int, looks: int,
                     sims: int, rng: np.random.Generator,
                     alpha: float = 0.05) -> float:
    """Fraction of experiments declared significant if we stop at the first look
    with p < alpha. Looks are equally spaced; the last look is the planned end."""
    batch = n_per_arm // looks
    a = np.cumsum(_interval(rng, baseline, looks, sims, batch), axis=1)
    b = np.cumsum(_interval(rng, baseline + true_lift, looks, sims, batch), axis=1)
    n = batch * np.arange(1, looks + 1)
    p = z_pvalues(a, n, b, n)
    return float(np.mean((p < alpha).any(axis=1)))


def simulate_ci_coverage(baseline: float, true_lift: float, n_per_arm: int,
                         sims: int, rng: np.random.Generator,
                         alpha: float = 0.05) -> float:
    """Share of simulated 95% Wald CIs that contain the true difference."""
    from scipy.stats import norm
    a = rng.binomial(n_per_arm, baseline, sims) / n_per_arm
    b = rng.binomial(n_per_arm, baseline + true_lift, sims) / n_per_arm
    se = np.sqrt(a * (1 - a) / n_per_arm + b * (1 - b) / n_per_arm)
    z = norm.ppf(1 - alpha / 2)
    d = b - a
    return float(np.mean((d - z * se <= true_lift) & (true_lift <= d + z * se)))
