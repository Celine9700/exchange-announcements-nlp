"""Forecasts that differ only in what they are allowed to see."""
from __future__ import annotations

import numpy as np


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
