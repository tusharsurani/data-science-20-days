# Interview questions

1. Why is the data split three ways, and which model or calibrator touches which split? (`src/credit.py`, `split_three`; `src/main.py`)
2. Why did PR-AUC and the policy value behave differently for the class-weighted LightGBM before and after Platt scaling? (`src/credit.py`, `make_models`, `fit_platt`; `results/metrics.json`)
3. Where does the approval threshold come from, and what happens to the result if the loss:gain assumption changes? (`src/credit.py`, `break_even_pd`, `net_value`; `policy_sensitivity_by_loss_ratio` in `results/metrics.json`)
4. Why is PR-AUC reported rather than only ROC-AUC, and what does the dummy baseline show? (`src/main.py`, `scores`)
5. What could leak in the feature engineering, and what makes these features safe? (`src/credit.py`, `add_features`; `tests/test_credit.py`)

## Extension exercises
1. Bootstrap the test set to put confidence intervals on the net-value differences between logistic regression and LightGBM.
2. Make the loss depend on `LIMIT_BAL` (exposure) instead of a flat amount and re-derive the per-client approval rule.
