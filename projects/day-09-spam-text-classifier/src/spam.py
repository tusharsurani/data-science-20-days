"""Core logic: loading, de-duplication, splitting, models, error analysis."""
from __future__ import annotations

import io
import re
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, precision_score, recall_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

URL = "https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip"
SEED = 42


def load(data_dir: Path) -> pd.DataFrame:
    """Download (once) and read the SMS Spam Collection; columns: label (0 ham, 1 spam), text."""
    path = data_dir / "SMSSpamCollection"
    if not path.exists():
        data_dir.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(URL, timeout=60) as r:
            payload = r.read()
        with zipfile.ZipFile(io.BytesIO(payload)) as zf:
            path.write_bytes(zf.read("SMSSpamCollection"))
    return parse(path.read_text(encoding="utf-8", errors="replace"))


def parse(raw: str) -> pd.DataFrame:
    rows = [ln.split("\t", 1) for ln in raw.splitlines() if "\t" in ln]
    df = pd.DataFrame(rows, columns=["label", "text"])
    df["label"] = (df["label"] == "spam").astype(int)
    return df


def drop_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    """Remove exact duplicate texts. Keeps the first copy; a text seen with both labels is dropped entirely."""
    nlabels = df.groupby("text")["label"].transform("nunique")
    return df[nlabels == 1].drop_duplicates("text").reset_index(drop=True)


def split(df: pd.DataFrame, test_size: float = 0.2) -> tuple[pd.DataFrame, pd.DataFrame]:
    tr, te = train_test_split(df, test_size=test_size, stratify=df["label"], random_state=SEED)
    return tr.reset_index(drop=True), te.reset_index(drop=True)


def make_pipeline(model: str, C: float = 1.0) -> Pipeline:
    """TF-IDF (word 1-2 grams, fitted inside the pipeline so only on training folds) + linear model."""
    tfidf = TfidfVectorizer(lowercase=True, ngram_range=(1, 2), min_df=2, sublinear_tf=True)
    if model == "logreg":
        clf = LogisticRegression(C=C, max_iter=1000, class_weight="balanced")
    elif model == "linear_svm":
        clf = LinearSVC(C=C, class_weight="balanced", max_iter=20000)
    else:
        raise ValueError(model)
    return Pipeline([("tfidf", tfidf), ("clf", clf)])


def tune(model: str, train: pd.DataFrame, grid: list[float], folds: int = 5) -> GridSearchCV:
    """Choose C by stratified CV on the training set only (scoring: spam F1)."""
    cv = StratifiedKFold(folds, shuffle=True, random_state=SEED)
    gs = GridSearchCV(make_pipeline(model), {"clf__C": grid}, scoring="f1", cv=cv, n_jobs=1)
    return gs.fit(train["text"], train["label"])


def scores(y_true, y_pred) -> dict[str, float]:
    return {
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "false_positives": int(((y_pred == 1) & (y_true == 0)).sum()),
        "false_negatives": int(((y_pred == 0) & (y_true == 1)).sum()),
    }


def text_traits(text: str) -> dict[str, bool]:
    """Simple surface traits used to describe why a ham message looks spammy."""
    letters = [c for c in text if c.isalpha()]
    upper = sum(c.isupper() for c in letters) / max(len(letters), 1)
    return {
        "has_number_5plus_digits": bool(re.search(r"\d{5,}", text)),
        "has_url_or_www": bool(re.search(r"https?://|www\.|\.com|\.co\.uk", text, re.I)),
        "has_currency": bool(re.search(r"[£$€]", text)),
        "mostly_upper": upper > 0.3,
        "promo_word": bool(re.search(r"\b(free|win|won|prize|offer|claim|urgent|txt|text|call|reply)\b", text, re.I)),
        "short_lt_25_chars": len(text) < 25,
    }


def trait_table(texts: pd.Series, reference: pd.Series) -> pd.DataFrame:
    """Share of false positives with each trait vs. share of all test ham with it."""
    a = pd.DataFrame([text_traits(t) for t in texts]).mean()
    b = pd.DataFrame([text_traits(t) for t in reference]).mean()
    return pd.DataFrame({"false_positives": a, "all_test_ham": b}).round(3)


def top_features(pipe: Pipeline, k: int = 12) -> dict[str, list[str]]:
    names = np.array(pipe.named_steps["tfidf"].get_feature_names_out())
    coef = pipe.named_steps["clf"].coef_.ravel()
    order = np.argsort(coef)
    return {"spam": names[order[::-1][:k]].tolist(), "ham": names[order[:k]].tolist()}
