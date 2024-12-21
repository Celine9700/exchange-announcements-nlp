from __future__ import annotations

import numpy as np

import events as ev
import features as ft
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


def build(rows: list[dict], delay_s: int) -> dict:
    """Turn study rows into arrays. Rows without enough market data are counted and left out."""
    names = ev.coin_table()
    keep, market, target, lost = [], [], [], 0
    for r in sorted(rows, key=lambda r: (r["at"], r["symbol"])):
        got = ft.inputs(r["symbol"], r["at"], delay_s)
        y = ft.outcomes(r["symbol"], got[1]) if got else None
        if y is None or not (np.isfinite(got[0]).all() and np.isfinite(y).all()):
            lost += 1
            continue
        keep.append(r)
        market.append(got[0])
        target.append(y)
    raw = [r["title"] + " . " + r["description"] for r in keep]
    text = [ft.mask(t, names) for t in raw]
    d = dict(rows=keep, lost=lost, market=np.array(market), target=np.array(target), text=np.array(text, object),
             event=np.array([r["lag"] == 0 for r in keep]), type=np.array([r["type"] for r in keep]),
             source=np.array([r["source"] for r in keep]), n_coins=np.array([r["n_coins"] for r in keep]),
             group=np.array([r["group"] for r in keep]), start=np.array([r["group_start"] for r in keep]),
             end=np.array([r["group_end"] for r in keep]), clear=np.array([r["gap"] <= ev.HOUR for r in keep]),
             lag=np.array([r["lag"] for r in keep]),
             keywords=np.array([ft.keyword_row(t, r["published"]) for t, r in zip(raw, keep)]))
    d["embedding"] = None
    d["weight"] = weights(d)
    return d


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


def shuffled(d: dict, seed: int, only: np.ndarray, dev_end: int) -> dict:
    """Give each announcement the words of another one of the same type in the same period half."""
    rng = np.random.default_rng(seed)
    order = np.arange(len(d["event"]))
    late = d["start"] >= dev_end
    first = {}
    for i in np.flatnonzero(d["event"] & only):
        first.setdefault((d["rows"][i]["source"], d["rows"][i]["id"]), i)
    source = {}
    for t in ev.TYPES:
        for half in (False, True):
            keys = [k for k, i in first.items() if d["type"][i] == t and late[i] == half]
            for k, j in zip(keys, rng.permutation(len(keys))):
                source[k] = first[keys[j]]
    for i in np.flatnonzero(d["event"] & only):
        order[i] = source[(d["rows"][i]["source"], d["rows"][i]["id"])]
    out = dict(d)
    for k in ("text", "keywords", "embedding"):
        if d[k] is not None:
            out[k] = d[k][order]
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


def depth_path(d: dict, use: np.ndarray, start: int = -120, stop: int = 360, step: int = 10) -> dict:
    """Log depth around the notice minus the same path in control hours, in ten-minute steps.

    Each path is measured from its own average in the hour before, and against BTC and ETH.
    """
    def path(r: dict) -> np.ndarray | None:
        d0 = ft.decision_minute(r["at"], 0)
        lines = []
        for s in (r["symbol"], *ft.MARKET_COINS):
            block = ft.minutes(s, d0 + start, d0 + stop)
            if block is None:
                return None
            x = np.where(block[:, 0] > 0, block[:, 0], np.nan)
            x = np.log(x)
            hour = x[-start - 60:-start]
            if np.isfinite(hour).sum() < ft.NEED:
                return None
            bins = x.reshape(-1, step)
            good = np.isfinite(bins).sum(1) >= step // 2
            mean = np.where(good, np.nansum(bins, 1) / np.maximum(np.isfinite(bins).sum(1), 1), np.nan)
            lines.append(mean - np.nanmean(hour))
        return lines[0] - (lines[1] + lines[2]) / 2

    controls: dict[int, list] = {}
    events = []
    wanted = {d["rows"][i]["row"] for i in np.flatnonzero(use)}
    for r in d["rows"]:
        if r["row"] in wanted:
            line = path(r)
            if line is not None:
                (events.append((r, line)) if r["lag"] == 0 else controls.setdefault(r["row"], []).append(line))
    out = {"minutes": list(range(start + step // 2, stop, step))}
    for t in ["all", *ev.TYPES]:
        lines = [(r, line - np.nanmean(controls[r["row"]], axis=0)) for r, line in events
                 if r["row"] in controls and t in ("all", r["type"])]
        lines = [(r, x) for r, x in lines if np.isfinite(x).all()]
        if len(lines) < 8:
            continue
        g, back = np.unique([r["group"] for r, _ in lines], return_inverse=True)
        mean = np.stack([np.bincount(back, c) / np.bincount(back) for c in np.array([x for _, x in lines]).T], 1)
        day = np.zeros(len(g), int)
        day[back] = [r["group_start"] // ev.DAY for r, _ in lines]
        q = np.quantile(boot(mean, day, 4000), [0.025, 0.975], axis=0)
        out[t] = dict(groups=len(g), mean=[float(v) for v in mean.mean(0)], low=[float(v) for v in q[0]],
                      high=[float(v) for v in q[1]])
    return out
