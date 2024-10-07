"""Forecasts that differ only in what they are allowed to see."""
from __future__ import annotations

import numpy as np
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer

from events import TYPES

NAMES = ["zero", "mean", "market", "type", "keywords", "tfidf", "embedding"]
TEXT = {"keywords", "tfidf", "embedding"}


def scaler(x: np.ndarray, w: np.ndarray):
    mid = np.average(x, axis=0, weights=w)
    size = np.sqrt(np.average((x - mid) ** 2, axis=0, weights=w))
    size[size < 1e-9] = 1.0
    return lambda z: (z - mid) / size


def ridge(x: np.ndarray, y: np.ndarray, w: np.ndarray, penalty: np.ndarray):
    """Weighted least squares with its own penalty for each column and a free intercept."""
    mx, my = np.average(x, axis=0, weights=w), np.average(y, weights=w)
    a = (x - mx) * np.sqrt(w)[:, None]
    b = (y - my) * np.sqrt(w)
    beta = np.linalg.solve(a.T @ a + np.diag(penalty), a.T @ b)
    return lambda z: my + (z - mx) @ beta, beta


def type_matrix(d: dict, i: np.ndarray) -> np.ndarray:
    """Event kind, exchange and number of coins. All zero for no-news control hours."""
    e = d["event"][i].astype(float)
    return np.column_stack([*[(d["type"][i] == t) * e for t in TYPES], (d["source"][i] == "okx") * e,
                            np.log(d["n_coins"][i]) * e])


class TextBlock:
    """Learns its columns from training announcements only. Control hours get zeros."""

    def __init__(self, kind: str, size: int):
        self.kind, self.size = kind, size

    def fit(self, d: dict, i: np.ndarray) -> "TextBlock":
        i = i[d["event"][i]]
        if self.kind == "tfidf":
            texts = d["text"][i]
            self.words = TfidfVectorizer(ngram_range=(1, 2), min_df=3, sublinear_tf=True,
                                         token_pattern=r"[a-z]{2,}").fit(texts)
            raw = self.words.transform(texts)
            self.shrink = TruncatedSVD(min(self.size, raw.shape[1] - 1), random_state=0).fit(raw)
        elif self.kind == "embedding":
            self.shrink = PCA(min(self.size, len(i) - 1), random_state=0).fit(d["embedding"][i])
        z = self._raw(d, i)
        self.scale = scaler(z, d["weight"][i])
        return self

    def _raw(self, d: dict, i: np.ndarray) -> np.ndarray:
        if self.kind == "keywords":
            return d["keywords"][i]
        if self.kind == "tfidf":
            return self.shrink.transform(self.words.transform(d["text"][i]))
        return self.shrink.transform(d["embedding"][i])

    def __call__(self, d: dict, i: np.ndarray) -> np.ndarray:
        return self.scale(self._raw(d, i)) * d["event"][i][:, None]
