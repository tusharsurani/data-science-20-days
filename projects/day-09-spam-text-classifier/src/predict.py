"""Command-line predictor.

Usage:
    python src/predict.py "WINNER! Claim your free prize now"
    echo "see you at 6?" | python src/predict.py
Trains on first use (needs the dataset, downloaded once) and caches models/spam_model.joblib.
"""
from __future__ import annotations

import sys
from pathlib import Path

import warnings

import joblib

import spam

warnings.filterwarnings("ignore", category=FutureWarning)
ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "spam_model.joblib"


def get_model():
    if MODEL_PATH.exists():
        return joblib.load(MODEL_PATH)
    df = spam.drop_duplicates(spam.load(ROOT / "data"))
    pipe = spam.make_pipeline("logreg", C=10.0).fit(df["text"], df["label"])
    MODEL_PATH.parent.mkdir(exist_ok=True)
    joblib.dump(pipe, MODEL_PATH)
    return pipe


def classify(pipe, texts: list[str]) -> list[tuple[str, float]]:
    probs = pipe.predict_proba(texts)[:, 1]
    return [("spam" if p >= 0.5 else "ham", float(p)) for p in probs]


def main(argv: list[str]) -> None:
    texts = argv or [ln.strip() for ln in sys.stdin if ln.strip()]
    if not texts:
        sys.exit("give a message as an argument or on stdin")
    pipe = get_model()
    for t, (label, p) in zip(texts, classify(pipe, texts)):
        print(f"{label}\tP(spam)={p:.3f}\t{t}")


if __name__ == "__main__":
    main(sys.argv[1:])
