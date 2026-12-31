# Day 9: SMS Spam Classifier (UCI SMS Spam Collection)

## Problem
Classify SMS messages as spam or ham with TF-IDF and a linear model, compare two linear models, and look closely at the false positives (ham flagged as spam), which are the costly error for a real user. A small command-line predictor is included.

## Dataset
UCI SMS Spam Collection: 5,574 English messages, 747 spam. Source: https://archive.ics.uci.edu/dataset/228/sms+spam+collection. Licence: CC BY 4.0. Downloaded at runtime into `data/` (git-ignored).

Exact duplicate texts are common (403 rows, 7%). **Duplicates are removed before splitting**, and any text that appears with both labels is dropped. This leaves 5,171 messages (12.6% spam), split 80/20 stratified into 4,136 train and 1,035 test.

## Approach
- **Baseline:** always predict ham (87.3% accuracy but zero recall; it shows why accuracy is the wrong headline here).
- **Features:** TF-IDF on lowercased word 1- and 2-grams, `min_df=2`, sublinear tf. The vectoriser sits inside a scikit-learn `Pipeline`, so it is fitted on training folds only (also during cross-validation).
- **Models:** logistic regression and linear SVM, both `class_weight="balanced"`. `C` is chosen from 7 values with 5-fold stratified CV on the training set, scored by spam F1. The test set is used once for the final numbers and not for any choice.
- **Duplicate check:** the same logistic regression trained and tested on a random split of the raw data, to measure what duplicates do to the scores.
- **Error analysis:** the false-positive texts, simple surface traits of those texts compared with all test ham, and the top-weighted features.

## Results
Test set, 1,035 messages (131 spam, 904 ham). Spam is the positive class.

| Model | Best C | CV F1 (train) | Precision | Recall | F1 | False positives | False negatives |
|---|---|---|---|---|---|---|---|
| Always ham (baseline) | n/a | n/a | 0.000 | 0.000 | 0.000 | 0 | 131 |
| Logistic regression | 10 | 0.951 | 0.938 | 0.916 | 0.927 | 8 | 11 |
| Linear SVM | 1 | 0.950 | 0.960 | 0.916 | 0.938 | 5 | 11 |

The two models are indistinguishable in cross-validation (0.951 vs 0.950). The gap on the test set is 3 messages, which is noise at this size, so I do not claim that one is better. Both make 11 false negatives; 16 test messages are misclassified by both.

Effect of duplicates (logistic regression, same settings): on a random split of the raw data, 12.1% of test texts also appear in training, and the scores rise to precision 0.966, recall 0.940, F1 0.952 (vs 0.938, 0.916, 0.927 after deduplication). The inflation is real but modest here, and it comes from one split.

![comparison](results/comparison.png)

### False-positive analysis (logistic regression, 8 messages)
The 8 ham messages flagged as spam:
- Contain spammy vocabulary but are legitimate: "Are you free now?can i call now?", "I'm at work. Please call", "I'm at home. Please call", "Dont you have message offer", "Your daily text from me – a favour this time".
- A genuine-looking bank security notice ("Please protect yourself from e-threats...") and a message about a site that sends free SMS (it reads like an ad, even though it is labelled ham). These two are arguably label noise or truly ambiguous.
- One very short message, "Glad to see your reply.", contains "reply", a strong spam feature.

Share of messages with each trait (false positives vs all 904 test ham):

| Trait | False positives | All test ham |
|---|---|---|
| Promo word (free, call, text, txt, reply...) | 87.5% | 8.4% |
| Shorter than 25 characters | 37.5% | 9.3% |
| Contains a URL-like token | 12.5% | 0.3% |
| Mostly upper case, currency symbol, 5+ digit number | 0% | 0.3% to 2.8% |

With only 8 false positives these shares are anecdotal. The pattern is that the model leans on single words such as "call", "text", "reply", "free", which are also in the top spam features (`txt, call, text, reply, www, mobile, free, uk, 150p, claim`). Missed spam (11 messages) is mostly spam written without the usual cues, for example a quiz question, a "Missed call alert" and a chatty message from "Lucy"; some of these have phone numbers that a number-pattern feature could catch.

All figures come from `results/metrics.json` (written by `python src/main.py`), including the full lists of false-positive and false-negative texts.

## Command-line predictor
```
python src/predict.py "WINNER! Claim your free prize, txt 80082 now" "ok see you at 6"
echo "are you free tonight?" | python src/predict.py
```
Prints label, P(spam) and the text. It loads `models/spam_model.joblib` (written by `main.py`, git-ignored); if missing it trains logistic regression (C=10) on all deduplicated data. The model uses a 0.5 threshold, with no tuning. Example output from a real run: the first message gave spam (P=0.999) and the second ham (P=0.002).

## How to run
```
pip install -r requirements.txt
python src/main.py     # about 12 s on 2 CPU cores; needs internet once to download the data
pytest                 # offline, about 1 s, tiny simulated fixtures
```

## Limitations
- Small test set: 131 spam and 904 ham messages, so one message moves recall by 0.8 points. A single split is used; differences between models are within noise.
- The data are old (collected around 2004 to 2012, mostly UK and Singapore English). Modern spam, other languages and phishing links will look different, so the scores say little about current performance.
- Only exact duplicates are removed. Near-duplicates (the same spam with a changed phone number) remain, so scores are probably still somewhat optimistic.
- Labels are not perfect; at least a couple of the false positives look ambiguous.
- Features are plain word n-grams; no character n-grams, no hand-made features and no threshold tuning. The trait analysis is descriptive, not causal.
- The CLI uses logistic regression so that it can output a probability, even if the SVM scored slightly better on the test set.
- Test fixtures are simulated toy messages, used only to check logic, not for any reported number.
