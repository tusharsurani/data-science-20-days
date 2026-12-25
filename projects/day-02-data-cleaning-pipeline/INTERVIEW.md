# Interview questions

1. Why is the median of the passenger's `pclass` × `sex` group used for age instead of the global median or the mean, and what does it do to the age distribution? (`src/cleaning.py` `impute_age`, `results/quality_before_after.png`)
2. Why was `deck` filled with an `Unknown` category rather than imputed, and why keep missingness flags? (`src/cleaning.py` `fill_deck`, `add_missing_flag`, `results/metrics.json` `checks`)
3. How would you change the pipeline so it does not leak information from test rows into training rows? (`src/cleaning.py` `impute_age`, `group_medians`)
4. Why were the 107 duplicate rows kept, and what evidence would make you drop them? (`src/report.py`, `README.md`)
5. Which of your tests would fail if someone reordered the steps in `clean()`, and what is missing from the test suite? (`tests/test_cleaning.py`)

## Extension exercises
1. Extract titles (Mr, Mrs, Miss, Master) from a name column in the original Kaggle file and test whether title-based age imputation beats the class × sex medians, measured by error on known ages.
2. Turn `clean()` into a scikit-learn-style `fit`/`transform` transformer and add a test showing that test-set medians never influence the fit.
