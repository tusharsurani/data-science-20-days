"""Run the full analysis: python src/main.py"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score

from rfm import (RFM_COLS, build_rfm, clean, fit_kmeans, k_sweep, load_raw, name_segments,
                 predict, quantile_rfm_segments, seed_stability, subsample_stability)

ROOT = Path(__file__).resolve().parents[1]
K = 4  # chosen after reading the k sweep (see README); kept fixed so the run is deterministic
HORIZON_DAYS = 180

# One practical action per segment type (written after reading the segment profiles).
ACTIONS = {
    "Champions": "Reward and retain: early access to new lines, loyalty perks; do not discount.",
    "Recent low spenders": "Grow basket size: bundle/threshold offers and a second-order nudge.",
    "At-risk big spenders": "Win back now: personal outreach or account-manager call before they lapse.",
    "Lapsed low spenders": "Cheap reactivation only: one low-cost email, then suppress from campaigns.",
}


def eta_squared(values: pd.Series, groups: np.ndarray) -> float:
    """Share of variance in `values` explained by group membership."""
    v = values.to_numpy(dtype=float)
    between = sum(len(v[groups == g]) * (v[groups == g].mean() - v.mean()) ** 2
                  for g in np.unique(groups))
    return float(between / ((v - v.mean()) ** 2).sum())


def main() -> None:
    raw = load_raw(ROOT / "data")
    df, audit = clean(raw)
    print(audit)
    last = df["InvoiceDate"].max()
    snapshot = last.normalize() + pd.Timedelta(days=1)
    rfm = build_rfm(df, snapshot)
    print(f"customers={len(rfm)} snapshot={snapshot.date()}")

    # --- choose k
    sweep = k_sweep(rfm, range(2, 9))
    print(sweep.round(3).to_string(index=False))
    sweep_rows = []
    for k in sweep["k"]:
        km, sc = fit_kmeans(rfm, int(k))
        ref = predict(km, sc, rfm)
        s = seed_stability(rfm, int(k), ref, n=10)
        sweep_rows.append({"k": int(k), "silhouette": float(sweep.loc[sweep.k == k, "silhouette"].iloc[0]),
                           "inertia": float(sweep.loc[sweep.k == k, "inertia"].iloc[0]),
                           "seed_ari_mean": float(np.mean(s)), "seed_ari_min": float(np.min(s))})
    print(pd.DataFrame(sweep_rows).round(3).to_string(index=False))

    # --- final model
    km, sc = fit_kmeans(rfm, K)
    labels = predict(km, sc, rfm)
    names = name_segments(rfm, labels)
    seg = pd.Series(labels, index=rfm.index).map(names)
    prof = rfm.groupby(seg).agg(customers=("recency", "size"), median_recency_days=("recency", "median"),
                                median_orders=("frequency", "median"), median_spend=("monetary", "median"),
                                total_spend=("monetary", "sum"))
    prof["share_of_customers"] = prof["customers"] / len(rfm)
    prof["share_of_revenue"] = prof["total_spend"] / prof["total_spend"].sum()
    prof["action"] = [ACTIONS.get(n.split(" (")[0], "") for n in prof.index]
    prof = prof.sort_values("share_of_revenue", ascending=False)
    print(prof.drop(columns="action").round(2).to_string())

    # --- stability
    seed_ari = seed_stability(rfm, K, labels, n=20)
    sub_ari = subsample_stability(rfm, K, labels, n=30, frac=0.8)
    print(f"seed ARI mean={np.mean(seed_ari):.3f} min={np.min(seed_ari):.3f}; "
          f"subsample ARI mean={np.mean(sub_ari):.3f} min={np.min(sub_ari):.3f}")

    # --- baseline: rule-based quintile RFM bands, compared with k-means
    base = quantile_rfm_segments(rfm).to_numpy()
    agreement = float(adjusted_rand_score(labels, base))

    # --- temporal check: segment on past data only, look at what happens next
    cutoff = snapshot - pd.Timedelta(days=HORIZON_DAYS)
    past = build_rfm(df, cutoff)
    fut = df[(df["InvoiceDate"] >= cutoff)].groupby("customer")["revenue"].sum()
    future_spend = fut.reindex(past.index).fillna(0.0)
    km_p, sc_p = fit_kmeans(past, K)
    lab_p = predict(km_p, sc_p, past)
    names_p = name_segments(past, lab_p)
    seg_p = pd.Series(lab_p, index=past.index).map(names_p)
    base_p = quantile_rfm_segments(past).to_numpy()
    future = pd.DataFrame({"future_spend": future_spend, "active": future_spend > 0}).groupby(seg_p).agg(
        customers=("active", "size"), pct_active_next_180d=("active", "mean"),
        mean_future_spend=("future_spend", "mean"))
    print(future.round(2).to_string())
    eta_km = eta_squared(future_spend, lab_p)
    eta_base = eta_squared(future_spend, base_p)
    print(f"future-spend variance explained: kmeans={eta_km:.3f} quantile baseline (3 bands)={eta_base:.3f}")

    # --- chart
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    colors = plt.cm.tab10(np.arange(len(names)))
    for (c, n), col in zip(sorted(names.items()), colors):
        m = labels == c
        axes[0].scatter(rfm["recency"][m], rfm["monetary"][m], s=6, alpha=0.5, color=col, label=n)
    axes[0].set(xscale="log", yscale="log", xlabel="Recency (days, log)", ylabel="Spend (log)",
                title="Customers by segment")
    axes[0].legend(markerscale=3, fontsize=8)
    axes[1].boxplot([sub_ari, seed_ari], tick_labels=["80% subsamples", "random seeds"])
    axes[1].set(ylabel="Adjusted Rand index vs reference", title="Stability of the 4 segments")
    fig.tight_layout()
    (ROOT / "results").mkdir(exist_ok=True)
    fig.savefig(ROOT / "results" / "segments_and_stability.png", dpi=120)

    metrics = {
        "data_audit": audit, "snapshot_date": str(snapshot.date()), "n_customers": int(len(rfm)),
        "k": K, "k_sweep": sweep_rows,
        "segments": json.loads(prof.round(4).to_json(orient="index")),
        "stability": {"seed_ari_mean": float(np.mean(seed_ari)), "seed_ari_min": float(np.min(seed_ari)),
                      "subsample_ari_mean": float(np.mean(sub_ari)), "subsample_ari_min": float(np.min(sub_ari))},
        "baseline_vs_kmeans_ari": agreement,
        "temporal_check": {"cutoff": str(cutoff.date()), "horizon_days": HORIZON_DAYS,
                           "segments": json.loads(future.round(4).to_json(orient="index")),
                           "future_spend_eta2_kmeans": eta_km, "future_spend_eta2_quantile_baseline": eta_base},
    }
    (ROOT / "results" / "metrics.json").write_text(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
