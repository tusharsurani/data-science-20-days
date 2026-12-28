# Interview questions

1. Why is `duration` removed, and how large is the effect of leaving it in? (`src/bank.py`, `LEAKY`, `prepare`; `results/metrics.json`)
2. Where is the preprocessing fit, and why does that matter for the out-of-fold threshold search? (`src/bank.py`, `make_models`, `oof_proba`)
3. How is the decision threshold derived from the call-cost and sale-value assumptions, and why is it close to cost/value? (`src/bank.py`, `net_value`, `best_threshold`)
4. Why does "call everyone" nearly match the model, and what does the sale-value sensitivity table say about when a model is worth using? (`src/main.py`; `results/metrics.json`)
5. What does the chronological check show about the random-split numbers? (`src/bank.py`, `chronological_split`; `src/main.py`)

## Extension exercises
1. Add probability calibration (for example isotonic, fit inside CV) and test whether the chosen threshold moves closer to cost/value.
2. Bootstrap the test set to put confidence intervals on the net-value difference between the model and "call everyone".
