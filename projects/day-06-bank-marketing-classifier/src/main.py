"""Run the full experiment: python src/main.py"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.base import clone
from sklearn.metrics import average_precision_score, roc_auc_score

from bank import (best_threshold, chronological_split, load_data, make_models, net_value,
                  oof_proba, prepare, random_split)

ROOT = Path(__file__).resolve().parents[1]
# ASSUMPTIONS (not from the dataset): euro-like units per call and per subscription.
CALL_COST = 1.0
SALE_VALUE = 20.0


def main() -> None:
    df = load_data(ROOT / "data")
    X, y = prepare(df)
    X_tr, X_te, y_tr, y_te = random_split(X, y)
    print(f"rows={len(X)} train={len(X_tr)} test={len(X_te)} "
          f"rate train={y_tr.mean():.3f} test={y_te.mean():.3f}")

    models = make_models(list(X.columns))
    rows, test_proba, oof = {}, {}, {}
    for name, m in models.items():
        oof[name] = oof_proba(m, X_tr, y_tr)
        fitted = clone(m).fit(X_tr, y_tr)
        test_proba[name] = fitted.predict_proba(X_te)[:, 1]
        rows[name] = {
            "roc_auc": float(roc_auc_score(y_te, test_proba[name])),
            "pr_auc": float(average_precision_score(y_te, test_proba[name])),
            "cv_roc_auc_train": float(roc_auc_score(y_tr, oof[name])),
        }
        print(name, {k: round(v, 3) for k, v in rows[name].items()})

    # --- why 'duration' is excluded: show what it would do to the score
    Xd, _ = prepare(df, drop_duration=False)
    Xd_tr, Xd_te, _, _ = random_split(Xd, y)
    leaky = clone(make_models(list(Xd.columns))["Gradient boosting"]).fit(Xd_tr, y_tr)
    leaky_auc = float(roc_auc_score(y_te, leaky.predict_proba(Xd_te)[:, 1]))
    print(f"Gradient boosting WITH duration (leaky): test ROC AUC {leaky_auc:.3f}")

    # --- cost-based decision: threshold picked on train out-of-fold, applied to test
    econ = {}
    for name in ["Logistic regression", "Gradient boosting"]:
        thr, oof_val = best_threshold(y_tr.to_numpy(), oof[name], CALL_COST, SALE_VALUE)
        econ[name] = {
            "threshold": thr,
            "test_net_value": net_value(y_te.to_numpy(), test_proba[name], thr, CALL_COST, SALE_VALUE),
            "test_calls": int((test_proba[name] >= thr).sum()),
            "test_subscriptions_reached": int(y_te.to_numpy()[test_proba[name] >= thr].sum()),
            "oof_net_value_at_threshold": oof_val,
        }
        print(name, econ[name])
    econ["Call nobody"] = {"test_net_value": 0.0, "test_calls": 0}
    econ["Call everyone"] = {
        "test_net_value": net_value(y_te.to_numpy(), np.ones(len(y_te)), 0.5, CALL_COST, SALE_VALUE),
        "test_calls": int(len(y_te)), "test_subscriptions_reached": int(y_te.sum())}
    econ["Default 0.5 threshold (gradient boosting)"] = {
        "threshold": 0.5,
        "test_net_value": net_value(y_te.to_numpy(), test_proba["Gradient boosting"], 0.5, CALL_COST, SALE_VALUE),
        "test_calls": int((test_proba["Gradient boosting"] >= 0.5).sum())}
    print(json.dumps(econ, indent=1))

    # --- sensitivity of the chosen threshold to the sale-value assumption
    sens = []
    for value in [5, 10, 20, 40, 80]:
        thr, _ = best_threshold(y_tr.to_numpy(), oof["Gradient boosting"], CALL_COST, value)
        sens.append({"sale_value": value, "break_even_call_cost_over_value": CALL_COST / value,
                     "chosen_threshold": thr,
                     "test_net_value": net_value(y_te.to_numpy(), test_proba["Gradient boosting"],
                                                 thr, CALL_COST, value),
                     "call_everyone_net_value": float(y_te.sum() * value - CALL_COST * len(y_te))})
    print(sens)

    # --- drift check: train on the first 80% of the file (time order), test on the last 20%
    Xc_tr, Xc_te, yc_tr, yc_te = chronological_split(X, y)
    gb = clone(models["Gradient boosting"]).fit(Xc_tr, yc_tr)
    pc = gb.predict_proba(Xc_te)[:, 1]
    thr_c, _ = best_threshold(yc_tr.to_numpy(), oof_proba(models["Gradient boosting"], Xc_tr, yc_tr),
                              CALL_COST, SALE_VALUE)
    drift = {
        "positive_rate_train": float(yc_tr.mean()), "positive_rate_test": float(yc_te.mean()),
        "roc_auc": float(roc_auc_score(yc_te, pc)), "threshold": thr_c,
        "test_net_value": net_value(yc_te.to_numpy(), pc, thr_c, CALL_COST, SALE_VALUE),
        "call_everyone_net_value": float(yc_te.sum() * SALE_VALUE - CALL_COST * len(yc_te)),
    }
    print("chronological drift check:", drift)

    metrics = {
        "n_rows": int(len(X)), "n_train": int(len(X_tr)), "n_test": int(len(X_te)),
        "positive_rate_train": float(y_tr.mean()), "positive_rate_test": float(y_te.mean()),
        "assumptions": {"call_cost": CALL_COST, "sale_value": SALE_VALUE,
                        "theoretical_threshold_if_calibrated": CALL_COST / SALE_VALUE,
                        "note": "assumed, not from the dataset"},
        "models": rows,
        "gradient_boosting_with_duration_test_roc_auc": leaky_auc,
        "economics": econ,
        "sale_value_sensitivity": sens,
        "chronological_drift_check": drift,
    }
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / "metrics.json").write_text(json.dumps(metrics, indent=2))

    # --- chart: net value vs threshold on the test set
    grid = np.linspace(0.01, 0.9, 90)
    fig, ax = plt.subplots(figsize=(7, 4.2))
    for name, color in [("Logistic regression", "#2a6f97"), ("Gradient boosting", "#d1495b")]:
        ax.plot(grid, [net_value(y_te.to_numpy(), test_proba[name], t, CALL_COST, SALE_VALUE)
                       for t in grid], label=name, color=color)
        ax.axvline(econ[name]["threshold"], color=color, ls=":", lw=1)
    ax.axhline(0, color="grey", lw=0.8)
    ax.axhline(econ["Call everyone"]["test_net_value"], color="black", ls="--", lw=1,
               label="Call everyone")
    ax.set_xlabel("Decision threshold (call if P(subscribe) >= t)")
    ax.set_ylabel(f"Test net value (cost {CALL_COST:g}/call, {SALE_VALUE:g}/sale)")
    ax.set_title("Net value vs threshold (dotted: threshold chosen on training folds)")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(ROOT / "results" / "net_value_vs_threshold.png", dpi=130)


if __name__ == "__main__":
    main()
