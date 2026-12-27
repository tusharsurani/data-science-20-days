import numpy as np
import pytest

from abtest import (analytic_power, diff_confint, sample_size_per_arm,
                    wilson_confint, z_test)
from simulate import simulate_ci_coverage, simulate_fixed, simulate_peeking


def test_sample_size_known_value():
    # 10% -> 11%, alpha .05, power .8: standard calculators give ~14,750 per arm
    assert 14_500 <= sample_size_per_arm(0.10, 0.01) <= 15_000


def test_sample_size_monotonic_and_validation():
    assert sample_size_per_arm(0.1, 0.02) < sample_size_per_arm(0.1, 0.01)
    assert sample_size_per_arm(0.1, 0.01, power=0.9) > sample_size_per_arm(0.1, 0.01)
    with pytest.raises(ValueError):
        sample_size_per_arm(0.1, 0.0)
    with pytest.raises(ValueError):
        sample_size_per_arm(0.99, 0.02)


def test_power_at_planned_n_is_about_target():
    n = sample_size_per_arm(0.1, 0.01)
    assert analytic_power(0.1, 0.01, n) == pytest.approx(0.8, abs=0.01)


def test_z_test_matches_hand_calculation():
    r = z_test(100, 1000, 130, 1000)
    pooled = 230 / 2000
    se = (pooled * (1 - pooled) * 2 / 1000) ** 0.5
    assert r.z == pytest.approx(0.03 / se)
    assert r.p_value == pytest.approx(0.0355, abs=0.0005)
    assert r.ci_low < r.abs_diff < r.ci_high


def test_z_test_no_difference_and_bad_input():
    assert z_test(50, 500, 50, 500).p_value == pytest.approx(1.0)
    with pytest.raises(ValueError):
        z_test(10, 5, 1, 5)


def test_ci_excludes_zero_iff_significant_roughly():
    lo, hi = diff_confint(100, 1000, 200, 1000)
    assert lo > 0
    lo, hi = diff_confint(100, 1000, 102, 1000)
    assert lo < 0 < hi


def test_wilson_within_bounds_at_extremes():
    lo, hi = wilson_confint(0, 50)
    assert lo == pytest.approx(0, abs=1e-12) and 0 < hi < 0.1
    lo, hi = wilson_confint(50, 50)
    assert hi == pytest.approx(1) and lo > 0.9


def test_false_positive_rate_near_alpha():
    rng = np.random.default_rng(0)
    assert simulate_fixed(0.1, 0.0, 2000, 4000, rng) == pytest.approx(0.05, abs=0.015)


def test_power_matches_formula():
    rng = np.random.default_rng(1)
    n = 3000
    sim = simulate_fixed(0.1, 0.02, n, 4000, rng)
    assert sim == pytest.approx(analytic_power(0.1, 0.02, n), abs=0.03)


def test_peeking_inflates_fpr_and_single_look_does_not():
    rng = np.random.default_rng(2)
    one = simulate_peeking(0.1, 0.0, 2000, 1, 4000, rng)
    many = simulate_peeking(0.1, 0.0, 2000, 20, 4000, rng)
    assert one < 0.075
    assert many > 0.15


def test_ci_coverage_near_nominal():
    rng = np.random.default_rng(3)
    assert simulate_ci_coverage(0.1, 0.02, 3000, 4000, rng) == pytest.approx(0.95, abs=0.02)
