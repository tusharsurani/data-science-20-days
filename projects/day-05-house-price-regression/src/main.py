"""Run the full experiment: python src/main.py"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from housing import (add_features, capped_share, cross_validate_models, error_by_group,
                     load_data, make_models, split, test_scores, TARGET)

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    df = add_features(load_data(ROOT / "data"))
    X_tr, X_te, y_tr, y_te = split(df)
    models = make_models()

    cv = cross_validate_models(models, X_tr, y_tr)
    print(cv.round(3).to_string(index=False))

    test = {}
    preds = {}
    for name, m in models.items():
        test[name], preds[name] = test_scores(m, X_tr, y_tr, X_te, y_te)
        print(name, {k: round(v, 3) for k, v in test[name].items()})
    best = "HistGradientBoosting"
    pred = preds[best]

    by_price = error_by_group(y_te, pred, y_te)
    by_income = error_by_group(y_te, pred, X_te["MedInc"])
    capped = (y_te >= 5.0 - 1e-9).to_numpy()
    cap_mae = float(np.abs(pred - y_te.to_numpy())[capped].mean())
    uncap_mae = float(np.abs(pred - y_te.to_numpy())[~capped].mean())
    cap_bias = float((pred - y_te.to_numpy())[capped].mean())
    # Coastal vs inland proxy: longitude/latitude are not split cleanly, so use Bay/LA boxes
    print(by_price.round(3).to_string(index=False))
    print(by_income.round(3).to_string(index=False))

    metrics = {
        "n_rows": int(len(df)), "n_train": int(len(X_tr)), "n_test": int(len(X_te)),
        "target_units": "$100,000",
        "cv": cv.set_index("model").to_dict(orient="index"),
        "test": test,
        "capped_share_all": capped_share(df[TARGET]),
        "best_model": best,
        "best_model_mae_capped_rows": cap_mae,
        "best_model_mae_uncapped_rows": uncap_mae,
        "best_model_bias_capped_rows": cap_bias,
        "error_by_true_price_quintile": by_price.assign(bin=by_price["bin"].astype(str)).to_dict(orient="records"),
        "error_by_income_quintile": by_income.assign(bin=by_income["bin"].astype(str)).to_dict(orient="records"),
    }
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / "metrics.json").write_text(json.dumps(metrics, indent=2))

    fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))
    ax[0].scatter(y_te, pred, s=4, alpha=0.25, color="#2a6f97")
    ax[0].plot([0, 5], [0, 5], color="#c0392b", lw=1)
    ax[0].set(xlabel="True median value ($100k)", ylabel="Predicted ($100k)", title="Test set: predicted vs true")
    labels = [f"Q{i+1}" for i in range(len(by_price))]
    ax[1].bar(labels, by_price["bias"], color="#2a6f97")
    ax[1].axhline(0, color="black", lw=0.8)
    ax[1].set(xlabel="True-price quintile (Q5 = most expensive)", ylabel="Mean (pred - true), $100k",
              title="Bias by true price")
    fig.tight_layout()
    fig.savefig(ROOT / "results" / "error_analysis.png", dpi=130)


if __name__ == "__main__":
    main()
