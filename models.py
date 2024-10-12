"""Forecasts that differ only in what they are allowed to see."""
from __future__ import annotations

import numpy as np
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.feature_extraction.text import TfidfVectorizer

from events import TYPES

NAMES = ["zero", "mean", "market", "type", "keywords", "tfidf", "embedding", "trees_type", "trees_tfidf"]
TEXT = {"keywords", "tfidf", "embedding", "trees_tfidf"}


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


def fit_predict(name: str, d: dict, train: np.ndarray, test: np.ndarray, y: np.ndarray, p: dict,
                keep: dict | None = None) -> np.ndarray:
    """Fit on `train` rows, forecast `test` rows. `p` holds the settings fixed in the protocol."""
    w = d["weight"] * np.where(d["event"], 1.0, p["control_weight"])
    if name == "zero":
        return np.zeros(len(test))
    if name == "mean":
        real = train[d["event"][train]]
        return np.full(len(test), np.average(y[real], weights=w[real]))
    market = scaler(d["market"][train], w[train])
    columns = [(market(d["market"][train]), market(d["market"][test]), p["market_penalty"])]
    if name != "market":
        columns.append((type_matrix(d, train), type_matrix(d, test), p["type_penalty"]))
    if name in TEXT:
        block = TextBlock(name.replace("trees_", ""), p["text_size"]).fit(d, train)
        columns.append((block(d, train), block(d, test), p["text_penalty"]))
    a, b = np.hstack([c[0] for c in columns]), np.hstack([c[1] for c in columns])
    if name.startswith("trees"):
        model = HistGradientBoostingRegressor(max_iter=p["trees"], learning_rate=0.05, max_leaf_nodes=8,
                                              min_samples_leaf=40, l2_regularization=10.0, random_state=0,
                                              early_stopping=False)
        return model.fit(a, y[train], sample_weight=w[train]).predict(b)
    penalty = np.concatenate([np.full(c[0].shape[1], c[2], float) for c in columns])
    predict, beta = ridge(a, y[train], w[train], penalty)
    if keep is not None:
        keep["beta"], keep["sizes"] = beta, [c[0].shape[1] for c in columns]
        keep["block"] = block if name in TEXT else None
    return predict(b)
