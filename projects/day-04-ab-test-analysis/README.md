# Day 4: A/B Test Analysis Toolkit

## Problem
Small, tested functions for analysing conversion A/B tests: sample-size planning, a
significance test and confidence intervals. Simulated experiments then check that the
tools behave as theory says (false-positive rate, power, CI coverage) and show why
"peeking" at results and stopping early is harmful.

## Dataset
**None. All data is SIMULATED** with `numpy` binomial draws from known true conversion
rates (10% baseline; 11% in the treatment arm when an effect is simulated). No real users
or business results are involved, and nothing is downloaded. No licence applies.

## Approach
- `src/abtest.py`: `sample_size_per_arm`, `analytic_power`, `z_test` (pooled two-proportion
  z-test, two-sided, with an unpooled Wald CI for B - A), `wilson_confint`.
- `src/simulate.py`: Monte-Carlo checks (fixed-horizon FPR and power, CI coverage, peeking).
- Peeking: the experiment is planned for `n` per arm but analysed at `k` equally spaced
  looks, stopping at the first p < 0.05. 20,000 simulations per scenario, seed 42.
- Baseline comparison: the single-look (planned, fixed-horizon) analysis is the reference.

## Results
Plan: baseline 10%, detect +1 percentage point, alpha 0.05, power 0.8 → **14,751 visitors per arm**.

| Check | Expected | Simulated |
|---|---|---|
| False-positive rate (no true effect) | 0.050 | 0.049 |
| Power (true lift +1pp) | 0.800 (formula 0.8000) | 0.797 |
| 95% CI coverage | 0.95 | 0.950 |

Peeking (no true effect, stop at first p < 0.05):

| Looks | 1 | 2 | 5 | 10 | 20 | 50 |
|---|---|---|---|---|---|---|
| False-positive rate | 0.049 | 0.083 | 0.142 | 0.192 | 0.251 | 0.322 |
| "Power" when +1pp is real | 0.798 | 0.824 | 0.847 | 0.868 | 0.883 | 0.901 |

Peeking raises apparent power slightly, but it does so by also accepting many more false
alarms, so a "significant" result no longer means 5% error. Full numbers, including the
power curve and one worked example experiment, are in `results/metrics.json`.

![peeking and power](results/peeking_and_power.png)

## How to run
```
pip install -r requirements.txt
python src/main.py   # ~3 s, writes results/metrics.json and the chart
pytest
```

## Limitations
- Simulations assume independent visitors, a constant true rate and equal allocation;
  real tests face novelty effects, bots, unequal splits and repeated users.
- The z-test and Wald CI are large-sample approximations; with few conversions use exact
  or Wilson methods (`wilson_confint` covers a single rate only).
- Peeking is shown with equally spaced looks and a fixed 0.05 threshold. Sequential
  methods (alpha spending, always-valid p-values) are not implemented.
- Two-sided tests only; no multiple-metric or multiple-variant corrections.
- Simulation results carry Monte-Carlo error of roughly ±0.002 to ±0.006.
