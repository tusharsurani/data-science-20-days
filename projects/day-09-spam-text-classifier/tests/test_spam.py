import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import spam  # noqa: E402
import predict  # noqa: E402

RAW = "\n".join(
    ["ham\tsee you at lunch", "ham\tsee you at lunch", "spam\tWIN free prize txt 80082 now",
     "ham\tok", "spam\tok", "ham\tcall me later please", "spam\tFree entry claim 150p reply now"]
)


def toy(n: int = 60) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    ham = [f"are we meeting at {rng.integers(1, 12)} for dinner tonight friend {i}" for i in range(n)]
    sp = [f"WIN free prize claim now txt {rng.integers(10000, 99999)} reply {i}" for i in range(n // 3)]
    return pd.DataFrame({"label": [0] * n + [1] * (n // 3), "text": ham + sp})


def test_parse_labels_and_tabs():
    df = spam.parse(RAW + "\nham\ttext\twith tab")
    assert set(df.label) == {0, 1}
    assert df.text.iloc[-1] == "text\twith tab"


def test_drop_duplicates_removes_copies_and_conflicting_labels():
    df = spam.drop_duplicates(spam.parse(RAW))
    assert df.text.is_unique
    assert "ok" not in set(df.text)  # same text labelled both ham and spam
    assert len(df) == 4


def test_split_has_no_text_overlap_and_is_stratified():
    df = spam.drop_duplicates(toy())
    tr, te = spam.split(df, 0.25)
    assert not set(tr.text) & set(te.text)
    assert abs(tr.label.mean() - te.label.mean()) < 0.03


def test_models_learn_toy_problem_and_tuning_uses_train_only():
    tr, te = spam.split(toy())
    for m in ("logreg", "linear_svm"):
        gs = spam.tune(m, tr, [0.3, 3], folds=3)
        s = spam.scores(te.label.values, gs.predict(te.text))
        assert s["f1"] > 0.9


def test_tfidf_vocabulary_comes_from_training_data_only():
    pipe = spam.make_pipeline("logreg").fit(["alpha beta", "alpha beta", "gamma delta", "gamma delta"], [0, 0, 1, 1])
    vocab = pipe.named_steps["tfidf"].vocabulary_
    assert "alpha" in vocab and "zebra" not in vocab
    assert pipe.predict(["zebra zebra"]).shape == (1,)  # unseen words do not crash


def test_scores_counts():
    y = np.array([0, 0, 1, 1]); p = np.array([1, 0, 1, 0])
    s = spam.scores(y, p)
    assert (s["false_positives"], s["false_negatives"]) == (1, 1)
    assert s["precision"] == 0.5 and s["recall"] == 0.5


def test_text_traits():
    t = spam.text_traits("FREE £100 at www.x.com call 0800123456")
    assert t["has_currency"] and t["has_url_or_www"] and t["has_number_5plus_digits"] and t["promo_word"]
    assert not spam.text_traits("see you soon")["has_currency"]


def test_cli_classify_returns_label_and_probability():
    tr = toy()
    pipe = spam.make_pipeline("logreg", 10).fit(tr.text, tr.label)
    out = predict.classify(pipe, ["WIN free prize claim now txt 12345 reply 1", "are we meeting at 5 for dinner"])
    assert [o[0] for o in out] == ["spam", "ham"]
    assert all(0 <= o[1] <= 1 for o in out)
