from __future__ import annotations

import numpy as np

import events as ev
import models


TAIL = 2 * ev.HOUR  # outcome hour plus the longest delay, rounded up


def assign_periods(rows: list[dict], dev_end: int, test_end: int) -> list[dict]:
    """Label each group dev or test by its first event, and drop groups that cross the line."""
    spans: dict[int, list[int]] = {}
    for r in rows:
        if r["lag"] == 0:
            spans.setdefault(r["group"], []).append(r["published"])
    kept = []
    for r in rows:
        times = spans.get(r["group"])
        if not times:
            continue
        first, last = min(times), max(times)
        if last + TAIL < dev_end:
            period = "dev"
        elif first >= dev_end and last + TAIL < test_end:
            period = "test"
        else:
            continue
        kept.append({**r, "period": period, "group_start": first, "group_end": last + TAIL})
    return kept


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


def group_means(d: dict, value: np.ndarray, use: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Average within each group, with the UTC day the group began."""
    g, back = np.unique(d["group"][use], return_inverse=True)
    mean = np.bincount(back, value[use]) / np.bincount(back)
    day = np.zeros(len(g), int)
    day[back] = d["start"][use] // ev.DAY
    return mean, day


def boot(columns: np.ndarray, day: np.ndarray, reps: int = 10_000, block: int = 7, seed: int = 1) -> np.ndarray:
    """Resample blocks of consecutive calendar days and return the mean of each column."""
    slot = (day - day.min()) // block
    k = slot.max() + 1
    total = np.stack([np.bincount(slot, c, k) for c in columns.T], 1)
    count = np.bincount(slot, minlength=k)
    pick = np.random.default_rng(seed).integers(0, k, (reps, k))
    return total[pick].sum(1) / count[pick].sum(1)[:, None]


def compare(d: dict, y, base, other, use) -> dict:
    """How much lower the squared error of `other` is, in percent of the error of `base`."""
    a, day = group_means(d, (y - base) ** 2, use)
    b, _ = group_means(d, (y - other) ** 2, use)
    draws = boot(np.column_stack([a, b]), day)
    gain = 100 * (1 - draws[:, 1] / draws[:, 0])
    point = 100 * (1 - b.mean() / a.mean())
    p = 2 * min((gain <= 0).mean(), (gain >= 0).mean())
    return dict(base_mse=float(a.mean()), other_mse=float(b.mean()), gain_percent=float(point),
                interval=[float(q) for q in np.quantile(gain, [0.025, 0.975])], p=float(max(p, 1e-4)),
                se=float(gain.std()), groups=int(len(a)), rows=int(use.sum()))


def holm(ps: dict[str, float]) -> dict[str, float]:
    out, worst = {}, 0.0
    for i, (k, v) in enumerate(sorted(ps.items(), key=lambda kv: kv[1])):
        worst = max(worst, min(1.0, v * (len(ps) - i)))
        out[k] = worst
    return out


def shifted(d: dict) -> dict:
    """Pretend each announcement came a week earlier: the week-before control plays the event."""
    out = dict(d, event=d["lag"] == 7)
    keep = d["lag"] != 0
    out = {k: (v[keep] if isinstance(v, np.ndarray) and len(v) == len(keep) else v) for k, v in out.items()}
    out["rows"] = [r for r, k in zip(d["rows"], keep) if k]
    out["weight"] = weights(out)
    return out


def event_study(d: dict, use: np.ndarray, column: int = 0) -> dict:
    """Outcome minus the average of the same coin's control hours, by type, with intervals."""
    controls: dict[int, list[float]] = {}
    for i in np.flatnonzero(~d["event"]):
        controls.setdefault(d["rows"][i]["row"], []).append(d["target"][i, column])
    diff = np.array([d["target"][i, column] - np.mean(controls[r["row"]]) if d["event"][i] and r["row"] in controls
                     else np.nan for i, r in enumerate(d["rows"])])
    out = {}
    for t in ["all", *ev.TYPES]:
        mask = use & np.isfinite(diff) & ((d["type"] == t) | (t == "all"))
        if mask.sum() >= 8:
            m, day = group_means(d, diff, mask)
            q = np.quantile(boot(m[:, None], day)[:, 0], [0.025, 0.975])
            out[t] = dict(mean=float(m.mean()), interval=[float(v) for v in q], groups=len(m), rows=int(mask.sum()))
    return out
