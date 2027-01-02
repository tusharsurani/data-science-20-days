"""Run the full experiment: python src/main.py"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.calibration import calibration_curve
from sklearn.metrics import (average_precision_score, brier_score_loss,
                             precision_recall_curve, roc_auc_score)

from credit import (apply_platt, best_cutoff, break_even_pd, expected_calibration_error,
                    fit_isotonic, fit_platt, load_data, make_models, net_value, prepare,
                    split_three)

ROOT = Path(__file__).resolve().parents[1]
# ASSUMPTIONS (not from the dataset): profit per good account and loss per defaulting account,
# in arbitrary currency units. Main case: a default costs 5x what a good account earns.
GAIN, LOSS = 1.0, 5.0
RATIOS = [1, 2, 3, 5, 8, 12]  # loss/gain ratios for the sensitivity table


def scores(y, p) -> dict:
    return {"roc_auc": float(roc_auc_score(y, p)), "pr_auc": float(average_precision_score(y, p)),
            "brier": float(brier_score_loss(y, p)), "ece": expected_calibration_error(y, p)}


def main() -> None:
    X, y = prepare(load_data(ROOT / "data"))
    X_tr, X_cal, X_te, y_tr, y_cal, y_te = split_three(X, y)
    yc, yt = y_cal.to_numpy(), y_te.to_numpy()
    print(f"rows={len(X)} train={len(X_tr)} cal={len(X_cal)} test={len(X_te)} "
          f"default rate: train={y_tr.mean():.3f} cal={y_cal.mean():.3f} test={y_te.mean():.3f}")

    raw_cal, raw_te, metrics = {}, {}, {}
    for name, m in make_models().items():
        m.fit(X_tr, y_tr)
        raw_cal[name] = m.predict_proba(X_cal)[:, 1]
        raw_te[name] = m.predict_proba(X_te)[:, 1]
        metrics[name] = scores(yt, raw_te[name])
        print(name, {k: round(v, 4) for k, v in metrics[name].items()})

    # --- calibration: fit on the calibration split only, evaluate on test
    cal_te, cal_metrics = {}, {}
    for name in ["Logistic regression", "LightGBM", "LightGBM (class-weighted)"]:
        iso = fit_isotonic(raw_cal[name], yc)
        platt = fit_platt(raw_cal[name], yc)
        cal_te[f"{name} + isotonic"] = iso.predict(raw_te[name])
        cal_te[f"{name} + Platt"] = apply_platt(platt, raw_te[name])
    for k, p in cal_te.items():
        cal_metrics[k] = scores(yt, p)
        print(k, {a: round(b, 4) for a, b in cal_metrics[k].items()})

    # calibrated probabilities used for policy: LightGBM + isotonic, LR as-is
    pd_lgbm = cal_te["LightGBM + isotonic"]
    pd_lr = raw_te["Logistic regression"]

    # --- lending policy (approve if PD below cut-off)
    def policy_table(gain: float, loss: float) -> dict:
        t = break_even_pd(gain, loss)
        return {
            "approve_all": net_value(yt, np.ones(len(yt), bool), gain, loss),
            "reject_all": 0.0,
            "logistic_at_break_even": net_value(yt, pd_lr < t, gain, loss),
            "lightgbm_calibrated_at_break_even": net_value(yt, pd_lgbm < t, gain, loss),
            "lightgbm_raw_at_break_even": net_value(yt, raw_te["LightGBM"] < t, gain, loss),
            "lightgbm_weighted_platt_at_break_even":
                net_value(yt, cal_te["LightGBM (class-weighted) + Platt"] < t, gain, loss),
            "lightgbm_weighted_raw_at_break_even":
                net_value(yt, raw_te["LightGBM (class-weighted)"] < t, gain, loss),
            "break_even_pd": t,
        }

    main_policy = policy_table(GAIN, LOSS)
    cut_raw = best_cutoff(yc, raw_cal["LightGBM"], GAIN, LOSS)
    main_policy["lightgbm_raw_tuned_cutoff_on_cal"] = net_value(yt, raw_te["LightGBM"] < cut_raw, GAIN, LOSS)
    main_policy["tuned_cutoff_value"] = cut_raw
    main_policy["approval_rate_lightgbm_calibrated"] = float((pd_lgbm < main_policy["break_even_pd"]).mean())
    main_policy["approval_rate_logistic"] = float((pd_lr < main_policy["break_even_pd"]).mean())
    sens = {str(r): policy_table(GAIN, float(r)) for r in RATIOS}
    print("policy (gain=1, loss=5):", {k: round(v, 3) for k, v in main_policy.items()})

    # --- charts
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.8))
    for name in ["Logistic regression", "LightGBM"]:
        pr, rc, _ = precision_recall_curve(yt, raw_te[name])
        ax[0].plot(rc, pr, label=f"{name} (PR-AUC {metrics[name]['pr_auc']:.3f})")
    ax[0].axhline(yt.mean(), color="grey", ls="--", label=f"base rate {yt.mean():.3f}")
    ax[0].set(xlabel="Recall", ylabel="Precision", title="Precision-recall (test)")
    ax[0].legend(fontsize=8)
    ax[1].plot([0, 1], [0, 1], "k--", label="perfect")
    for label, p in [("LightGBM raw", raw_te["LightGBM"]),
                     ("LightGBM weighted raw", raw_te["LightGBM (class-weighted)"]),
                     ("LightGBM + isotonic", pd_lgbm)]:
        f, m = calibration_curve(yt, p, n_bins=10, strategy="quantile")
        ax[1].plot(m, f, marker="o", label=label)
    ax[1].set(xlabel="Mean predicted PD", ylabel="Observed default rate", title="Reliability (test)")
    ax[1].legend(fontsize=8)
    rs = np.array(RATIOS)
    for key, lab in [("approve_all", "approve all"), ("logistic_at_break_even", "logistic"),
                     ("lightgbm_calibrated_at_break_even", "LightGBM calibrated"),
                     ("lightgbm_raw_at_break_even", "LightGBM raw")]:
        ax[2].plot(rs, [sens[str(r)][key] for r in RATIOS], marker="o", label=lab)
    ax[2].axhline(0, color="grey", lw=0.8)
    ax[2].set(xlabel="Loss per default / gain per good account", ylabel="Net value on test set",
              title="Policy value vs. cost assumption")
    ax[2].legend(fontsize=8)
    fig.tight_layout()
    (ROOT / "results").mkdir(exist_ok=True)
    fig.savefig(ROOT / "results" / "summary.png", dpi=120)

    out = {"n_rows": int(len(X)), "test_default_rate": float(yt.mean()),
           "assumptions": {"gain_per_good_account": GAIN, "loss_per_default": LOSS,
                           "note": "assumed, not from the dataset"},
           "models_raw": metrics, "models_calibrated": cal_metrics,
           "policy_main": main_policy, "policy_sensitivity_by_loss_ratio": sens}
    (ROOT / "results" / "metrics.json").write_text(json.dumps(out, indent=2))
    print("wrote results/metrics.json")


if __name__ == "__main__":
    main()
