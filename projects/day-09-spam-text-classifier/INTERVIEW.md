# Interview questions

1. Why are exact duplicates removed before the train/test split, and what happens to a text that appears with both labels? (`src/spam.py`: `drop_duplicates`; `results/metrics.json`: `logreg_without_dedup`)
2. How do you make sure the TF-IDF vocabulary and the choice of `C` never see the test set? (`src/spam.py`: `make_pipeline`, `tune`; `tests/test_spam.py`)
3. Logistic regression and the linear SVM score almost the same. How would you decide whether the difference is real, and which model did the code pick for error analysis and why? (`src/main.py`; `results/metrics.json`)
4. Why is accuracy a poor headline metric here, and which error matters more for a user, false positives or false negatives? How would you move the decision threshold? (`src/main.py`: baseline; `src/predict.py`: `classify`)
5. What do the false positives have in common, and how much can you trust that conclusion with so few examples? (`src/spam.py`: `text_traits`, `trait_table`; `README.md` false-positive section)

## Extension exercises
1. Add character n-gram TF-IDF (or a phone-number/URL pattern feature) and measure whether it reduces false negatives without increasing false positives. Use repeated stratified CV instead of one split so the comparison has error bars.
2. Add near-duplicate removal (for example, normalising digits before comparing texts) and report how far the scores fall. Then add a precision-targeted threshold (say, at most 1% of ham flagged) chosen on the training data via cross-validated probabilities.
