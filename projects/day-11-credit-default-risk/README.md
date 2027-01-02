# Day 11 – Credit Default Risk Model

## Problem
Predict which credit-card clients will miss their payment next month, give probabilities that can be
trusted as probabilities, and use them in a simple lending policy under *stated, assumed* costs.

## Dataset
UCI **Default of Credit Card Clients** (Yeh & Lien, Taiwan, April–Sept 2005), 30,000 clients, 23 inputs,
22.1% default. Source: <https://archive.ics.uci.edu/dataset/350>. Licence: CC BY 4.0. Downloaded at
runtime into `data/` (git-ignored). Undocumented codes (EDUCATION 0/5/6, MARRIAGE 0) are merged into
"other". `SEX` is **not** used as a feature (a deliberate choice for a credit decision; this is not a
fairness audit). 35 rows are identical apart from `ID`; they are kept as they may be different clients.

## Approach
- Stratified split: 60% train, 20% calibration, 20% test (fixed seed). Models fit on train only; calibrators
  fit on the calibration split only; the test split is used once for reporting.
- Features: raw columns plus row-wise extras (max delay, number of late months, utilisation, repayment ratio).
  No statistic is computed across rows, so nothing can leak.
- Models: prior-only dummy baseline, scaled logistic regression, LightGBM, and LightGBM with
  `scale_pos_weight=3.5` (to show how reweighting for imbalance distorts probabilities).
- Calibration: Platt scaling and isotonic regression. Metrics: ROC-AUC, **PR-AUC**, Brier score, ECE (10 bins).
- Policy: approve if predicted default probability < gain/(gain+loss). **Assumptions (not from the data):**
  an approved good account earns +1, an approved defaulter loses 5 (so break-even PD = 0.167). A sensitivity
  table varies the loss:gain ratio from 1 to 12. Values are in arbitrary units on the 6,000-row test set.

## Results (test set, n = 6,000)

| Model | ROC-AUC | PR-AUC | Brier | ECE |
|---|---|---|---|---|
| Prior (dummy) | 0.500 | 0.221 | 0.172 | 0.000 |
| Logistic regression | 0.759 | 0.521 | 0.139 | 0.011 |
| **LightGBM** | **0.790** | **0.579** | **0.132** | 0.010 |
| LightGBM, class-weighted | 0.791 | 0.578 | 0.173 | 0.191 |
| – weighted + Platt | 0.791 | 0.578 | 0.132 | 0.014 |
| – weighted + isotonic | 0.789 | 0.558 | 0.132 | 0.014 |
| LightGBM + Platt | 0.790 | 0.579 | 0.132 | 0.012 |
| LightGBM + isotonic | 0.788 | 0.559 | 0.132 | 0.016 |

Lending policy, gain 1 / loss 5 (net value, higher is better):

| Policy | Net value |
|---|---|
| Approve everyone | -1,962 |
| Reject everyone | 0 |
| Logistic regression at break-even PD | 1,264 |
| LightGBM (isotonic-calibrated) at break-even PD | 1,399 |
| LightGBM (raw) at break-even PD | 1,430 |
| LightGBM class-weighted, raw, at break-even PD | 611 |
| LightGBM class-weighted + Platt, at break-even PD | 1,461 |

Sensitivity (net value; loss:gain ratio → approve all / logistic / LightGBM calibrated):
1 → 3,346 / 3,545 / 3,604; 3 → 692 / 2,213 / 2,323; 8 → -5,943 / 317 / 816; 12 → -11,251 / 96 / 315.
Full numbers in `results/metrics.json`; chart in `results/summary.png`.

![summary](results/summary.png)

## Findings
- LightGBM beats logistic regression (PR-AUC 0.579 vs 0.521) on a single split; both far exceed the 0.221 base rate.
- Plain LightGBM and logistic regression were **already well calibrated** (ECE about 0.01), so calibration did
  not help them; isotonic regression actually lowered PR-AUC (ties created by its step function) and slightly raised ECE.
- Class weighting left ranking unchanged but wrecked probabilities (ECE 0.19); Platt scaling repaired them
  (ECE 0.014), which turned a policy value of 611 into 1,461.
- The policy only pays off because defaults cost more than good accounts earn. At a loss ratio of 1 "approve
  everyone" is within 8% of the model (3,346 vs 3,604); at higher ratios it loses money and the model matters more.
  LightGBM's edge over logistic regression grows with the ratio (e.g. 816 vs 317 at 8).
- Differences of a few dozen units between LightGBM variants (e.g. 1,399 vs 1,430) are within noise for 6,000 rows;
  no confidence intervals were computed.

## How to run
```bash
pip install -r requirements.txt
python src/main.py   # about 5 seconds after download
pytest
```

## Limitations
- Single split, no confidence intervals, no hyperparameter search. Model ranking could change with other seeds.
- Gain and loss figures are assumptions; real lending economics (interest, exposure, recoveries, limits) are not modelled.
- Data is from one Taiwanese bank in 2005 with no time ordering usable for an out-of-time test; the policy
  ignores customers rejected historically (selection bias is not addressed).
- Excluding `SEX` does not remove proxies for it; no fairness assessment was done.
