# Interview questions

1. Why does the sample-size formula use a different standard error under the null and the alternative, and what happens to the required n if the baseline rate moves from 10% to 50%? (`src/abtest.py`, `sample_size_per_arm`)
2. The simulated false-positive rate is 0.049 at one look. What does that number verify, and what would it not catch? (`src/simulate.py`, `simulate_fixed`)
3. Explain why stopping at the first p < 0.05 inflates the error rate, and why the "power" rises too. (`src/simulate.py`, `simulate_peeking`; `results/metrics.json`)
4. The test uses a pooled SE but the CI an unpooled one. Why, and can they disagree? (`src/abtest.py`, `z_test`, `diff_confint`)
5. How would you decide whether to trust a normal approximation for a test with 20 conversions per arm? (`tests/test_abtest.py`, `src/abtest.py`)

## Extension exercises
1. Implement a sequential rule (e.g. O'Brien-Fleming or Pocock alpha spending) and show in simulation that it keeps the false-positive rate near 5% across looks.
2. Add Fisher's exact test and compare its false-positive rate and power with the z-test at small sample sizes.
