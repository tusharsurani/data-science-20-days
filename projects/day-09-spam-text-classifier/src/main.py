"""Run the full SMS spam experiment: dedupe, split, tune, compare, error analysis, charts."""
from __future__ import annotations

import json
import warnings
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import spam

warnings.filterwarnings("ignore", category=FutureWarning)  # sklearn 1.10 C->alpha notice
ROOT = Path(__file__).resolve().parents[1]
GRID = [0.1, 0.3, 1, 3, 10, 30, 100]
NAMES = {"logreg": "Logistic regression", "linear_svm": "Linear SVM"}


def main() -> None:
    raw = spam.load(ROOT / "data")
    df = spam.drop_duplicates(raw)
    out: dict = {"rows_raw": len(raw), "rows_dedup": len(df),
                 "duplicates_removed": len(raw) - len(df),
                 "spam_share_raw": round(float(raw.label.mean()), 4),
                 "spam_share_dedup": round(float(df.label.mean()), 4)}

    train, test = spam.split(df)
    out["train_rows"], out["test_rows"] = len(train), len(test)
    out["baseline_majority_class"] = spam.scores(test.label.values, np.zeros(len(test), dtype=int))
    out["baseline_majority_class"]["accuracy"] = float(1 - test.label.mean())

    preds, fitted = {}, {}
    for key in NAMES:
        gs = spam.tune(key, train, GRID)
        pipe = gs.best_estimator_
        preds[key] = pipe.predict(test["text"])
        fitted[key] = pipe
        out[key] = {"best_C": gs.best_params_["clf__C"], "cv_f1": round(float(gs.best_score_), 4),
                    **spam.scores(test.label.values, preds[key]),
                    "accuracy": float((preds[key] == test.label.values).mean())}

    # Effect of leaving duplicates in: random split of the raw data, same model settings.
    rtr, rte = spam.split(raw)
    pipe = spam.make_pipeline("logreg", C=out["logreg"]["best_C"]).fit(rtr["text"], rtr.label)
    leaky = spam.scores(rte.label.values, pipe.predict(rte["text"]))
    leaky["test_texts_also_in_train"] = round(float(rte["text"].isin(set(rtr["text"])).mean()), 4)
    out["logreg_without_dedup"] = leaky

    # Error analysis on the model with the higher CV F1 (chosen on training data, not on the test set).
    best = max(NAMES, key=lambda k: out[k]["cv_f1"])
    out["best_model"] = best
    test = test.assign(pred=preds[best])
    fp = test[(test.pred == 1) & (test.label == 0)]
    fn = test[(test.pred == 0) & (test.label == 1)]
    ham = test[test.label == 0]["text"]
    out["false_positive_traits"] = spam.trait_table(fp["text"], ham).to_dict()
    out["false_positive_texts"] = fp["text"].tolist()
    out["false_negative_texts"] = fn["text"].tolist()
    out["top_features"] = spam.top_features(fitted[best])
    both = int(((preds["logreg"] != test.label.values) & (preds["linear_svm"] != test.label.values)).sum())
    out["errors_both_models"] = both

    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / "metrics.json").write_text(json.dumps(out, indent=2))

    # Chart: metrics per model + baseline-free comparison with/without dedup.
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    labels = ["precision", "recall", "f1"]
    x = np.arange(3)
    for i, (k, c) in enumerate(zip(NAMES, ["#1f77b4", "#d95f02"])):
        ax[0].bar(x + i * 0.38, [out[k][m] for m in labels], 0.38, label=NAMES[k], color=c)
    ax[0].set_xticks(x + 0.19, labels)
    ax[0].set_ylim(0.8, 1.04)
    ax[0].set_title("Held-out test set (deduplicated)")
    ax[0].legend(loc="upper center", ncol=2, frameon=False)
    for i, (name, d, c) in enumerate([("with dups", leaky, "#888888"), ("deduped", out["logreg"], "#1f77b4")]):
        ax[1].bar(np.arange(2) + i * 0.38, [d["recall"], d["precision"]], 0.38, label=name, color=c)
    ax[1].set_xticks(np.arange(2) + 0.19, ["recall", "precision"])
    ax[1].set_ylim(0.8, 1.04)
    ax[1].set_title("Logistic regression: effect of duplicates")
    ax[1].legend(loc="upper center", ncol=2, frameon=False)
    fig.tight_layout()
    fig.savefig(ROOT / "results" / "comparison.png", dpi=130)

    # Final model for the CLI: tuned C, fitted on all deduplicated data.
    if best == "linear_svm":  # CLI needs probabilities; use logreg with its own tuned C
        best_cli, c_cli = "logreg", out["logreg"]["best_C"]
    else:
        best_cli, c_cli = best, out[best]["best_C"]
    final = spam.make_pipeline(best_cli, C=c_cli).fit(df["text"], df["label"])
    (ROOT / "models").mkdir(exist_ok=True)
    joblib.dump(final, ROOT / "models" / "spam_model.joblib")

    print(json.dumps({k: v for k, v in out.items() if not k.endswith("_texts")}, indent=1))


if __name__ == "__main__":
    main()
