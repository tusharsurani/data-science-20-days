# Interview questions

1. Why is the mean baseline's R² about 0 on the test set, and what does it tell you about the other models' scores? (`src/housing.py`, `make_models`; `results/metrics.json`)
2. Ridge's scaler sits inside a `Pipeline`. What leakage would occur if you scaled before cross-validating? (`src/housing.py`, `cross_validate_models`)
3. Why does the best model over-predict cheap blocks and under-predict expensive ones? (`src/main.py`; `results/error_analysis.png`)
4. How does the $500k cap affect training and evaluation, and what would you do about it? (`src/main.py`, capped-row metrics in `results/metrics.json`)
5. Why is a random train/test split optimistic for this data, and how would you build a fairer one? (`src/housing.py`, `split`)

## Extension exercises
1. Replace the random split with a spatial one, for example grouped by latitude/longitude grid cells, and report how much the test error grows.
2. Tune the tree ensemble with nested CV and test whether the engineered features help with an ablation.
