from __future__ import annotations

import numpy as np


def weights(d: dict) -> np.ndarray:
    """Each group counts once however many coins it names, and its controls count once in all."""
    out = np.zeros(len(d["group"]))
    for flag in (True, False):
        mask = d["event"] == flag
        _, back, count = np.unique(d["group"][mask], return_inverse=True, return_counts=True)
        out[mask] = 1.0 / count[back]
    return out
