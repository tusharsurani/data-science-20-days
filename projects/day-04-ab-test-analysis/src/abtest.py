"""Core statistics for two-arm conversion A/B tests (two-sided, pooled z-test)."""
from __future__ import annotations

from dataclasses import dataclass
from math import ceil, sqrt

import numpy as np
from scipy.stats import norm


def sample_size_per_arm(baseline: float, mde_abs: float, alpha: float = 0.05,
                        power: float = 0.8) -> int:
    """Visitors needed per arm to detect an absolute lift `mde_abs` over `baseline`."""
    if not 0 < baseline < 1 or not 0 < baseline + mde_abs < 1:
        raise ValueError("baseline and baseline + mde_abs must lie in (0, 1)")
    if mde_abs == 0:
        raise ValueError("mde_abs must be non-zero")
    p1, p2 = baseline, baseline + mde_abs
    p_bar = (p1 + p2) / 2
    z_a, z_b = norm.ppf(1 - alpha / 2), norm.ppf(power)
    num = (z_a * sqrt(2 * p_bar * (1 - p_bar))
           + z_b * sqrt(p1 * (1 - p1) + p2 * (1 - p2))) ** 2
    return ceil(num / mde_abs**2)


def analytic_power(baseline: float, mde_abs: float, n_per_arm: int,
                   alpha: float = 0.05) -> float:
    """Approximate power of the two-sided z-test for a given sample size."""
    p1, p2 = baseline, baseline + mde_abs
    p_bar = (p1 + p2) / 2
    z_a = norm.ppf(1 - alpha / 2)
    se_null = sqrt(2 * p_bar * (1 - p_bar) / n_per_arm)
    se_alt = sqrt((p1 * (1 - p1) + p2 * (1 - p2)) / n_per_arm)
    d = abs(mde_abs)
    return float(norm.cdf((d - z_a * se_null) / se_alt)
                 + norm.cdf((-d - z_a * se_null) / se_alt))


@dataclass(frozen=True)
class TestResult:
    rate_a: float
    rate_b: float
    abs_diff: float
    rel_lift: float
    z: float
    p_value: float
    ci_low: float
    ci_high: float


def z_test(conv_a: int, n_a: int, conv_b: int, n_b: int,
           alpha: float = 0.05) -> TestResult:
    """Two-proportion z-test (pooled SE) with an unpooled Wald CI for B - A."""
    if min(n_a, n_b) <= 0 or not (0 <= conv_a <= n_a and 0 <= conv_b <= n_b):
        raise ValueError("invalid counts")
    pa, pb = conv_a / n_a, conv_b / n_b
    pooled = (conv_a + conv_b) / (n_a + n_b)
    se0 = sqrt(pooled * (1 - pooled) * (1 / n_a + 1 / n_b))
    z = (pb - pa) / se0 if se0 > 0 else 0.0
    p = float(2 * norm.sf(abs(z)))
    lo, hi = diff_confint(conv_a, n_a, conv_b, n_b, alpha)
    return TestResult(pa, pb, pb - pa, (pb - pa) / pa if pa > 0 else float("nan"),
                      z, p, lo, hi)


def diff_confint(conv_a: int, n_a: int, conv_b: int, n_b: int,
                 alpha: float = 0.05) -> tuple[float, float]:
    """Wald confidence interval for p_B - p_A."""
    pa, pb = conv_a / n_a, conv_b / n_b
    se = sqrt(pa * (1 - pa) / n_a + pb * (1 - pb) / n_b)
    d, z = pb - pa, norm.ppf(1 - alpha / 2)
    return d - z * se, d + z * se


def wilson_confint(conv: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    """Wilson score interval for a single proportion."""
    z = norm.ppf(1 - alpha / 2)
    p = conv / n
    denom = 1 + z**2 / n
    centre = (p + z**2 / (2 * n)) / denom
    half = z * sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denom
    return centre - half, centre + half


def z_pvalues(conv_a: np.ndarray, n_a: np.ndarray | int, conv_b: np.ndarray,
              n_b: np.ndarray | int) -> np.ndarray:
    """Vectorised two-sided pooled z-test p-values (used by the simulations)."""
    pa, pb = conv_a / n_a, conv_b / n_b
    pooled = (conv_a + conv_b) / (n_a + n_b)
    se = np.sqrt(pooled * (1 - pooled) * (1 / n_a + 1 / n_b))
    with np.errstate(divide="ignore", invalid="ignore"):
        z = np.where(se > 0, (pb - pa) / se, 0.0)
    return 2 * norm.sf(np.abs(z))
