# Day 5: House Price Regression (California)

## Problem
Predict the median house value of a California census block group from its census features. Compare a mean baseline, ridge regression and a tree ensemble with cross-validation, then look at where the best model fails.

## Dataset
California housing (1990 census, 20,640 block groups, 8 features). It comes from StatLib (Pace & Barry, 1997) and is fetched at runtime with `sklearn.datasets.fetch_california_housing` into `data/` (git-ignored). The data derives from US census figures. I did not find an explicit licence statement, so check the scikit-learn and StatLib terms before redistributing it. Target units are $100,000. Values are capped at 5.0 ($500k).

## Approach
- 80/20 train/test split (seed 42). The test set is used once, at the end.
- Three extra row-wise features: rooms per person, bedroom ratio and log population. They use no fitted statistics.
- 5-fold CV on the training set only. Ridge's scaler is inside a `Pipeline`, so it is refit in each fold.
- Models: mean baseline, Ridge (alpha=1, standardised) and `HistGradientBoostingRegressor` (300 iterations, default settings, not tuned).
- Error analysis of the best model by true-price quintile and income quintile, plus the rows capped at $500k.

## Results
Errors are in $100k.

| Model | CV RMSE (± sd) | CV MAE | CV R² | Test RMSE | Test MAE | Test R² |
|---|---|---|---|---|---|---|
| Mean baseline | 1.156 ± 0.012 | 0.914 | -0.000 | 1.145 | 0.906 | -0.000 |
| Ridge | 0.681 ± 0.022 | 0.484 | 0.652 | 0.675 | 0.486 | 0.652 |
| HistGradientBoosting | 0.464 ± 0.011 | 0.308 | 0.839 | 0.452 | 0.301 | 0.844 |

Where the best model fails (test set, 4,128 rows):

| True-price quintile | MAE | Mean (pred − true) |
|---|---|---|
| Q1 (cheapest) | 0.203 | +0.160 |
| Q2 | 0.231 | +0.110 |
| Q3 | 0.230 | +0.071 |
| Q4 | 0.315 | −0.011 |
| Q5 (dearest) | 0.526 | −0.303 |

- The model regresses toward the mean. It over-predicts cheap blocks and under-predicts expensive ones.
- Rows capped at $500k are 4.8% of the data. Their MAE is 0.628 and their bias is −0.576, against an MAE of 0.286 for uncapped rows. The cap is part of the target, so these errors are partly an artefact of how the target was built.
- MAE rises with income, from 0.247 in the lowest quintile to 0.364 in the highest. Bias stays near zero across income quintiles.

![error analysis](results/error_analysis.png)

## How to run
```
pip install -r requirements.txt
python src/main.py   # downloads data on first run, writes results/
pytest
```
The full run takes well under a few minutes on CPU. Numbers come from `results/metrics.json`.

## Limitations
- The data is from 1990, and the units are block groups rather than individual houses.
- The $500k cap censors the target. I did not model it, for example with a censored loss.
- The test split is random, so neighbouring blocks can fall on both sides. A spatial split would likely give worse scores.
- There was no hyperparameter tuning, and the feature additions were not ablated.
- Latitude and longitude are used as raw features, so geographic failure patterns were not analysed.
- Only one seed and one split were used. The CV sd gives a rough sense of the noise.
