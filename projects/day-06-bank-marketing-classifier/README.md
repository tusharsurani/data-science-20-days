# Day 6: Marketing Response Classifier (UCI Bank Marketing)

## Problem
A Portuguese bank phoned customers to sell a term deposit. Can we predict who will subscribe **before** the call, and decide whom to call using explicit cost and value assumptions?

## Dataset
UCI Bank Marketing, `bank-full.csv` (45,211 rows, 16 features, target `y`; 11.7% subscribed). Source: https://archive.ics.uci.edu/dataset/222/bank+marketing. Licence: CC BY 4.0. Citation: Moro, Cortez and Rita (2014). It is downloaded at runtime into `data/` (git-ignored).

## Why `duration` is excluded
`duration` is the length of the call in seconds. It is only known after the call ends, and a call that ends in a sale is long almost by definition. A model cannot use it to decide whom to call. Including it inflates the score: gradient boosting reaches test ROC AUC **0.933 with it vs 0.803 without** (same split, `results/metrics.json`).

## Approach
- Row-wise cleaning only: `pdays = -1` becomes a "contacted before" flag. `unknown` is kept as a category.
- scikit-learn `Pipeline`s with a `ColumnTransformer`. Scaling and one-hot encoding are fit inside each CV fold and on training data only.
- Models: prior baseline (always predicts the base rate), logistic regression, histogram gradient boosting.
- Stratified 80/20 random split. All tuning of the threshold uses 5-fold out-of-fold predictions on the **training** set. The test set is used once.
- **Cost assumptions (invented for illustration, not from the data):** a call costs 1 unit, a subscription is worth 20 units. Calling a customer with probability `p` pays off when `p * 20 > 1`, so a well-calibrated model gives a break-even threshold of 1/20 = 0.05. I grid-search the threshold on out-of-fold predictions and compare it with that value.

## Results (test set, 9,043 customers)
| Model | ROC AUC | PR AUC |
|---|---|---|
| Prior baseline | 0.500 | 0.117 |
| Logistic regression | 0.772 | 0.411 |
| Gradient boosting | 0.803 | 0.467 |

Net value of the call policy (units under the assumptions above):

| Policy | Threshold | Calls | Net value |
|---|---|---|---|
| Call nobody | - | 0 | 0 |
| Call everyone | - | 9,043 | 12,117 |
| Gradient boosting, default 0.5 | 0.50 | 381 | 4,619 |
| Logistic regression, cost-based | 0.04 | 7,196 | 12,804 |
| **Gradient boosting, cost-based** | **0.06** | 5,028 | **13,052** |

![net value](results/net_value_vs_threshold.png)

Sensitivity to the assumed sale value (call cost fixed at 1), gradient boosting:

| Sale value | Chosen threshold | Model net value | Call-everyone net value |
|---|---|---|---|
| 5 | 0.16 | 1,602 | -3,753 |
| 10 | 0.09 | 4,790 | 1,537 |
| 20 | 0.06 | 13,052 | 12,117 |
| 40 | 0.03 | 33,598 | 33,277 |
| 80 | 0.01 | 75,597 | 75,597 |

## Reading the results honestly
- The default 0.5 threshold is a poor business choice here: it calls few people and gives about a third of the cost-based value. The right threshold comes from the economics, and it lands near the theoretical 0.05.
- With cheap calls and valuable sales the gain over "call everyone" is small: +935 units (+8%) at value 20, and none at value 80. The model only pays off clearly when calls are relatively expensive (value 5 to 10). The threshold is a decision about assumptions, not a property of the data.
- The 0.06 vs 0.04 gap between the two models' thresholds, and the small gap between the two models' net values, are within what a single test split can produce. I did not compute confidence intervals.
- **Drift:** the file is in time order. Training on the first 80% and testing on the last 20% gives ROC AUC 0.699, and the positive rate jumps from 6.7% to 31.6%. Calling everyone then beats the model (48,078 vs 45,367). The random-split numbers above would be optimistic for a future campaign.

## How to run
```
pip install -r requirements.txt
python src/main.py    # downloads data, writes results/metrics.json and the chart (~1 min)
pytest                # offline, uses synthetic fixtures
```

## Limitations
- Cost and value numbers are assumptions; results change with them (see sensitivity table).
- Random split ignores time ordering; the drift check shows this matters.
- The dataset has no year column and no customer ID; repeat contacts of the same customer may sit in both train and test.
- Single seed, no hyperparameter tuning, no probability calibration check.
- Features such as `campaign`, `pdays` and `previous` come from the same campaign and are known before a given call, but the data covers 2008-2010 only.
