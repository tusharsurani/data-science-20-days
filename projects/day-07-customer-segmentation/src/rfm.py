"""Data loading, RFM features, clustering and stability helpers."""
from __future__ import annotations

import io
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.preprocessing import StandardScaler

URL = "https://archive.ics.uci.edu/static/public/502/online+retail+ii.zip"
RFM_COLS = ["recency", "frequency", "monetary"]


def load_raw(data_dir: Path) -> pd.DataFrame:
    """Download the UCI Online Retail II workbook once, cache both sheets as CSV."""
    csv = data_dir / "online_retail_ii.csv"
    if not csv.exists():
        data_dir.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(URL, timeout=120) as r:
            zf = zipfile.ZipFile(io.BytesIO(r.read()))
        sheets = pd.read_excel(io.BytesIO(zf.read("online_retail_II.xlsx")), sheet_name=None)
        pd.concat(sheets.values(), ignore_index=True).to_csv(csv, index=False)
    return pd.read_csv(csv, dtype={"Invoice": str, "StockCode": str}, parse_dates=["InvoiceDate"])


def clean(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    """Keep real customer sales lines. Returns cleaned frame and a row-count audit."""
    audit = {"raw_rows": len(df)}
    df = df.drop_duplicates()  # the two yearly sheets overlap in early Dec 2010
    audit["after_exact_duplicates"] = len(df)
    df = df.dropna(subset=["Customer ID"])
    audit["after_missing_customer"] = len(df)
    df = df[~df["Invoice"].str.startswith("C")]  # cancellations/returns
    df = df[(df["Quantity"] > 0) & (df["Price"] > 0)]
    audit["after_returns_and_nonpositive"] = len(df)
    df = df[df["StockCode"].str.match(r"^\d{5}")]  # drops POST, DOT, BANK CHARGES, ...
    audit["after_non_product_codes"] = len(df)
    df = df.assign(revenue=df["Quantity"] * df["Price"], customer=df["Customer ID"].astype(int))
    return df, audit


def build_rfm(df: pd.DataFrame, snapshot: pd.Timestamp) -> pd.DataFrame:
    """RFM per customer using only rows strictly before `snapshot`."""
    d = df[df["InvoiceDate"] < snapshot]
    g = d.groupby("customer")
    out = pd.DataFrame({
        "recency": (snapshot - g["InvoiceDate"].max()).dt.total_seconds() / 86400,
        "frequency": g["Invoice"].nunique(),
        "monetary": g["revenue"].sum(),
    })
    return out


def transform(rfm: pd.DataFrame, scaler: StandardScaler | None = None):
    """log1p then standardise. Pass a fitted scaler to reuse training statistics."""
    logged = np.log1p(rfm[RFM_COLS].to_numpy(dtype=float))
    if scaler is None:
        scaler = StandardScaler().fit(logged)
    return scaler.transform(logged), scaler


def fit_kmeans(rfm: pd.DataFrame, k: int, seed: int = 0, n_init: int = 10):
    Z, scaler = transform(rfm)
    km = KMeans(n_clusters=k, n_init=n_init, random_state=seed).fit(Z)
    return km, scaler


def predict(km: KMeans, scaler: StandardScaler, rfm: pd.DataFrame) -> np.ndarray:
    Z, _ = transform(rfm, scaler)
    return km.predict(Z)


def quantile_rfm_segments(rfm: pd.DataFrame) -> pd.Series:
    """Rule-based baseline: quintile scores (1-5) summed; 3 bands by total score."""
    r = pd.qcut(-rfm["recency"], 5, labels=False, duplicates="drop") + 1
    f = pd.qcut(rfm["frequency"].rank(method="first"), 5, labels=False) + 1
    m = pd.qcut(rfm["monetary"].rank(method="first"), 5, labels=False) + 1
    total = r + f + m
    return pd.cut(total, [0, 6, 10, 15], labels=[0, 1, 2]).astype(int)


def seed_stability(rfm: pd.DataFrame, k: int, ref: np.ndarray, n: int = 20) -> list[float]:
    """ARI between a reference clustering and single-init fits with other seeds."""
    Z, _ = transform(rfm)
    return [adjusted_rand_score(ref, KMeans(k, n_init=1, random_state=100 + s).fit_predict(Z))
            for s in range(n)]


def subsample_stability(rfm: pd.DataFrame, k: int, ref: np.ndarray, n: int = 30,
                        frac: float = 0.8, seed: int = 0) -> list[float]:
    """Fit (scaler + KMeans) on a random subsample, label ALL customers, compare to ref."""
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        idx = rng.choice(len(rfm), int(frac * len(rfm)), replace=False)
        km, sc = fit_kmeans(rfm.iloc[idx], k, seed=int(rng.integers(1e6)), n_init=3)
        out.append(adjusted_rand_score(ref, predict(km, sc, rfm)))
    return out


def k_sweep(rfm: pd.DataFrame, ks: range, seed: int = 0) -> pd.DataFrame:
    Z, _ = transform(rfm)
    rows = []
    for k in ks:
        km = KMeans(k, n_init=10, random_state=seed).fit(Z)
        rows.append({
            "k": k, "inertia": float(km.inertia_),
            "silhouette": float(silhouette_score(Z, km.labels_, sample_size=min(5000, len(Z)),
                                                 random_state=seed)),
        })
    return pd.DataFrame(rows)


def name_segments(rfm: pd.DataFrame, labels: np.ndarray) -> dict[int, str]:
    """Name clusters by comparing cluster medians with overall medians."""
    med = rfm.groupby(labels)[RFM_COLS].median()
    overall = rfm[RFM_COLS].median()
    names: dict[int, str] = {}
    for c, row in med.iterrows():
        recent = row["recency"] < overall["recency"]
        valuable = row["monetary"] > overall["monetary"]
        names[int(c)] = {(True, True): "Champions", (True, False): "Recent low spenders",
                         (False, True): "At-risk big spenders",
                         (False, False): "Lapsed low spenders"}[(bool(recent), bool(valuable))]
    base = dict(names)
    counts = pd.Series(list(base.values())).value_counts()
    seen: dict[str, int] = {}
    for c in sorted(base):  # number duplicates deterministically: "X (1)", "X (2)"
        if counts[base[c]] > 1:
            seen[base[c]] = seen.get(base[c], 0) + 1
            names[c] = f"{base[c]} ({seen[base[c]]})"
    return names
