from __future__ import annotations

import numpy as np

import models


def weights(d: dict) -> np.ndarray:
    """Each group counts once however many coins it names, and its controls count once in all."""
    out = np.zeros(len(d["group"]))
    for flag in (True, False):
        mask = d["event"] == flag
        _, back, count = np.unique(d["group"][mask], return_inverse=True, return_counts=True)
        out[mask] = 1.0 / count[back]
    return out


def walk(name: str, d: dict, edges: list[int], y: np.ndarray, p: dict, only: np.ndarray, every_row=False) -> np.ndarray:
    """Forecast each period with a model fitted on groups that ended before it began.

    `only` marks rows that may be used at all. Forecasts are made for events, or for every
    row when `every_row` is set. Rows never forecast stay NaN.
    """
    out = np.full(len(y), np.nan)
    for a, b in zip(edges, edges[1:]):
        train = np.flatnonzero(only & (d["end"] < a))
        test = np.flatnonzero(only & (d["start"] >= a) & (d["start"] < b) & (d["event"] | every_row))
        if len(test):
            assert not set(d["group"][train]) & set(d["group"][test])
            out[test] = models.fit_predict(name, d, train, test, y, p)
    return out
