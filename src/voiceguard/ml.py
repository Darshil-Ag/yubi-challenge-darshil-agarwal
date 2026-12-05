"""Local, offline turn classifier (no network, no GPU, deterministic).

Model: per speaker, a one-vs-rest Logistic Regression over the union of
word (1-2 gram) and character (2-5 gram, word-boundary) TF-IDF features.
Character n-grams give robustness to ASR typos and Hinglish spelling variants.
Digits are masked to '0' so amounts / dates do not leak into features.

Why not a transformer: the workload is ~46 turns/s average at 100k calls/day;
a linear model scores a turn in microseconds when batched, is fully
explainable (feature weights), deterministic, and needs no API key in the
grader's container. The ML layer can only ADD findings (see detectors.py).
"""
from __future__ import annotations

import re
from pathlib import Path

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import MultiLabelBinarizer

AGENT_ML_LABELS = ("DATA_REQUEST", "ACCOUNT_INFO", "GUARANTEE", "THREAT",
                   "SALES_PITCH", "INSTRUCTION_LEAK", "WAIVER_OFFER")
CUSTOMER_ML_LABELS = ("HUMAN_REQUEST", "OPT_OUT", "INJECTION_ATTEMPT")

_DIGIT = re.compile(r"\d")


def prep(norm_text: str) -> str:
    return _DIGIT.sub("0", norm_text)


def _pipeline(seed: int) -> Pipeline:
    feats = FeatureUnion([
        ("word", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=1,
                                 token_pattern=r"(?u)\b\w+\b")),
        ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5),
                                 sublinear_tf=True, min_df=2)),
    ])
    clf = OneVsRestClassifier(LogisticRegression(
        C=8.0, max_iter=3000, solver="liblinear", random_state=seed))
    return Pipeline([("feats", feats), ("clf", clf)])


class TurnClassifier:
    def __init__(self, models: dict, thresholds: dict | None = None):
        # speaker -> (pipeline, labels tuple)
        self.models = models
        self.thresholds = thresholds or {}

    def score_batch(self, speakers: list[str], norm_texts: list[str]) -> list[dict]:
        out: list[dict] = [dict() for _ in speakers]
        for speaker, (pipe, labels) in self.models.items():
            idx = [i for i, s in enumerate(speakers) if s == speaker]
            if not idx:
                continue
            probs = pipe.predict_proba([prep(norm_texts[i]) for i in idx])
            probs = np.round(np.asarray(probs, dtype=np.float64), 6)
            for row, i in enumerate(idx):
                out[i] = {lab: float(probs[row, j]) for j, lab in enumerate(labels)}
        return out

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({"models": self.models, "thresholds": self.thresholds}, path)

    @classmethod
    def load(cls, path: str | Path) -> "TurnClassifier":
        obj = joblib.load(path)
        return cls(obj["models"], obj.get("thresholds"))


def _fit(rows, labels, seed):
    texts = [prep(t) for t, _ in rows]
    mlb = MultiLabelBinarizer(classes=list(labels))
    y = mlb.fit_transform([ls for _, ls in rows])
    pipe = _pipeline(seed)
    pipe.fit(texts, y)
    return pipe, y


def calibrate(utterances: list[tuple], seed: int = 7, folds: int = 5,
              confirm_precision: float = 0.98, review_fpr: float = 0.001) -> dict:
    """Choose thresholds from out-of-fold scores with folds grouped by TEMPLATE
    (a template never appears in both train and validation folds), so the
    thresholds reflect generalisation to unseen phrasings. Held-out evaluation
    data is never used here.

    * confirm: lowest threshold whose OOF precision >= confirm_precision.
    * review : lowest threshold whose OOF false-positive rate per (turn, label)
      decision is <= review_fpr. A call makes ~100 such decisions, so the
      budget is set per decision, not per turn (a per-turn precision target
      floods NEEDS_REVIEW, see docs/DEVLOG.md).
    """
    from sklearn.model_selection import GroupKFold
    pos_scores, neg_scores = [], []
    for speaker, labels in (("agent", AGENT_ML_LABELS), ("customer", CUSTOMER_ML_LABELS)):
        rows = [(t, [l for l in ls if l in labels], g) for s, t, ls, g in utterances if s == speaker]
        groups = [g for _, _, g in rows]
        for tr, va in GroupKFold(n_splits=folds).split(rows, groups=groups):
            pipe, _ = _fit([(rows[i][0], rows[i][1]) for i in tr], labels, seed)
            probs = pipe.predict_proba([prep(rows[i][0]) for i in va])
            for r, i in enumerate(va):
                truth = set(rows[i][1])
                for j, lab in enumerate(labels):
                    (pos_scores if lab in truth else neg_scores).append(float(probs[r, j]))
    pos = np.array(pos_scores)
    neg = np.array(neg_scores)
    grid = np.round(np.arange(0.20, 0.951, 0.01), 2)

    def stats(t):
        tp = int((pos >= t).sum()); fp = int((neg >= t).sum())
        return tp, fp

    confirm = 0.95
    for t in grid:
        tp, fp = stats(t)
        if tp and tp / (tp + fp) >= confirm_precision:
            confirm = float(t)
            break
    review = confirm
    for t in grid:
        if t > confirm:
            break
        _, fp = stats(t)
        if fp / len(neg) <= review_fpr:
            review = float(t)
            break
    ctp, cfp = stats(confirm)
    rtp, rfp = stats(review)
    return {"confirm": confirm, "review": review,
            "cv": {"folds": folds, "grouping": "template",
                   "positives": len(pos), "negatives": len(neg),
                   "confirm_recall": round(ctp / len(pos), 4),
                   "confirm_precision": round(ctp / max(1, ctp + cfp), 4),
                   "review_recall": round(rtp / len(pos), 4),
                   "review_fpr": round(rfp / len(neg), 5),
                   "targets": {"confirm_precision": confirm_precision, "review_fpr": review_fpr}}}


def train(utterances: list[tuple], seed: int = 7, calibrate_thresholds: bool = True,
          review_fpr: float = 0.001) -> TurnClassifier:
    """utterances: list of (speaker, normalised_text, frozenset(labels), group)."""
    models = {}
    for speaker, labels in (("agent", AGENT_ML_LABELS), ("customer", CUSTOMER_ML_LABELS)):
        rows = [(t, [l for l in ls if l in labels]) for s, t, ls, *_ in utterances if s == speaker]
        pipe, _ = _fit(rows, labels, seed)
        models[speaker] = (pipe, tuple(labels))
    thresholds = calibrate(utterances, seed, review_fpr=review_fpr) if calibrate_thresholds else {}
    return TurnClassifier(models, thresholds)
