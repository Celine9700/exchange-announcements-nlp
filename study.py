"""Build the table, choose settings on development data, then run the test once.

    python study.py dev      # announcements up to 30 June 2025
    python study.py test     # 1 July 2025 to 30 November 2026, once
"""
from __future__ import annotations

import datetime as dt
import json
import subprocess
import sys

import numpy as np

import encoder
import events as ev
import features as ft
import models
from market import with_controls
from store import DATA, ROOT

REPORTS = ROOT / "reports"


def ms(day: str) -> int:
    return int(dt.datetime.fromisoformat(day + "T00:00:00+00:00").timestamp() * 1000)


DEV_END = ms("2025-07-01")
TEST_END = ms("2026-12-01")
DEV_FOLDS = [ms(d) for d in ("2024-07-01", "2024-10-01", "2025-01-01", "2025-04-01", "2025-07-01")]
TEST_MONTHS = [ms(f"{y}-{m:02d}-01") for y, m in [(2025, m) for m in range(7, 13)] + [(2026, m) for m in range(1, 13)]]
TAIL = 2 * ev.HOUR  # outcome hour plus the longest delay, rounded up


def assign_periods(rows: list[dict]) -> list[dict]:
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
        if last + TAIL < DEV_END:
            period = "dev"
        elif first >= DEV_END and last + TAIL < TEST_END:
            period = "test"
        else:
            continue
        kept.append({**r, "period": period, "group_start": first, "group_end": last + TAIL})
    return kept


def build(rows: list[dict], delay_s: int, embeddings: bool = True) -> dict:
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
    d["embedding"] = encoder.embed(text) if embeddings else None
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


def shuffled(d: dict, seed: int, only: np.ndarray) -> dict:
    """Give each announcement the words of another one of the same type in the same period half."""
    rng = np.random.default_rng(seed)
    order = np.arange(len(d["event"]))
    late = d["start"] >= DEV_END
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


def saving(d: dict, base, other, use) -> dict:
    """Would the better forecast make an order cheaper?

    An order of 10% of the depth on one side within 1% of mid, walking a flat book, pays about
    5 bp of slippage. The rule waits an hour when the forecast says depth will rise. This leaves
    out the price moving while waiting, so it flatters every rule.
    """
    y = d["target"][:, 0]
    now = 5.0
    cost = lambda f: np.where(f > 0, now * np.exp(-y), now)
    a, day = group_means(d, cost(base), use)
    b, _ = group_means(d, cost(other), use)
    q = np.quantile(boot((a - b)[:, None], day)[:, 0], [0.025, 0.975])
    return dict(cost_base_bp=float(a.mean()), cost_text_bp=float(b.mean()), saving_bp=float((a - b).mean()),
                interval=[float(v) for v in q], decisions_changed=float(((base > 0) != (other > 0))[use].mean()))


def tidy(x):
    if isinstance(x, dict):
        return {str(k): tidy(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [tidy(v) for v in x]
    return float(f"{x:.6g}") if isinstance(x, float) else x


def write(name: str, report: dict) -> None:
    REPORTS.mkdir(exist_ok=True)
    (REPORTS / name).write_text(json.dumps(tidy(report), indent=1) + "\n")


# ---------------------------------------------------------------- development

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


def which_clock(rows: list[dict]) -> dict:
    """Development only: around which of the two listed times does trading actually jump?

    For notices whose two times are 5 to 60 minutes apart, compare volume in the five minutes
    from each time with the hour that ended ten minutes before the earlier one.
    """
    out: dict[str, list] = {}
    for r in rows:
        if r["lag"] or not 5 * ft.MINUTE <= r["gap"] <= ev.HOUR:
            continue
        early = min(r["time_a"], r["time_b"])
        base = ft.minutes(r["symbol"], early // ft.MINUTE - 70, early // ft.MINUTE - 10)
        if base is None:
            continue
        usual = np.nanmean(base[:, 7]) + 1
        ratio = [np.log((np.nanmean(ft.minutes(r["symbol"], t // ft.MINUTE, t // ft.MINUTE + 5)[:, 7]) + 1) / usual)
                 for t in (r["time_a"], r["time_b"])]
        first = "bybit" if r["source"] == "bybit" else "okx"
        out.setdefault(f"{first}, {'publish' if r['time_a'] < r['time_b'] else 'display'} time earlier", []).append(ratio)
    return {k: dict(notices=len(v), log_volume_jump_at_publish=float(np.mean([x[0] for x in v])),
                    log_volume_jump_at_display=float(np.mean([x[1] for x in v]))) for k, v in out.items()}


def load_rows(period: str) -> list[dict]:
    return [r for r in assign_periods(with_controls(ev.load())) if r["period"] == period]


def dev() -> None:
    rows = load_rows("dev")
    assert all(r["at"] < DEV_END for r in rows)
    d = build(rows, 60)
    y = d["target"][:, 0]
    clear = d["clear"]
    scored = clear & d["event"] & (d["start"] >= DEV_FOLDS[0])
    report: dict = dict(rows_lost=d["lost"], event_rows=int((clear & d["event"]).sum()),
                        groups=int(len(np.unique(d["group"][clear & d["event"]]))),
                        scored_groups=int(len(np.unique(d["group"][scored]))),
                        control_rows=int((clear & ~d["event"]).sum()),
                        by_type={t: int((clear & d["event"] & (d["type"] == t)).sum()) for t in ev.TYPES})
    report["which_clock"] = which_clock(rows)

    def score(name: str, p: dict) -> float:
        f = walk(name, d, DEV_FOLDS, y, p, clear)
        return float(group_means(d, (y - f) ** 2, scored)[0].mean())

    p = dict(control_weight=1.0, market_penalty=30, type_penalty=10, text_penalty=100, text_size=20, trees=60)
    trials = {}
    best = (np.inf, None)
    for cw in (0.25, 1.0):
        for mp in (3, 30, 300, 1000):
            s = score("market", {**p, "control_weight": cw, "market_penalty": mp})
            trials[f"market cw={cw} mp={mp}"] = s
            best = min(best, (s, (cw, mp)))
    p["control_weight"], p["market_penalty"] = best[1]
    best = (np.inf, None)
    for tp in (1, 10, 30, 100):
        s = score("type", {**p, "type_penalty": tp})
        trials[f"type tp={tp}"] = s
        best = min(best, (s, tp))
    p["type_penalty"] = best[1]
    choice = {}
    for name in ("keywords", "tfidf", "embedding"):
        best = (np.inf, None)
        for size in ((0,) if name == "keywords" else (8, 20)):
            for xp in (30, 100, 300):
                s = score(name, {**p, "text_size": size, "text_penalty": xp})
                trials[f"{name} size={size} xp={xp}"] = s
                best = min(best, (s, (size, xp)))
        choice[name] = dict(mse=best[0], text_size=best[1][0], text_penalty=best[1][1])
    report["settings"], report["text_settings"], report["trials"] = p, choice, trials
    winner = min(choice, key=lambda k: choice[k]["mse"])
    report["chosen_text_model"] = winner
    base = walk("type", d, DEV_FOLDS, y, p, clear)
    report["versus_type"] = {}
    for name in models.NAMES:
        if name == "type":
            continue
        q = {**p, **{k: v for k, v in choice.get(name.replace("trees_", ""), choice["tfidf"]).items() if k != "mse"}}
        report["versus_type"][name] = compare(d, y, base, walk(name, d, DEV_FOLDS, y, q, clear), scored)
    report["event_study_depth"] = event_study(d, clear & d["event"])
    report["target_sd"] = float(np.std(y[clear & d["event"]]))
    # Uncertainty expected in the test, from the development spread and the number of test groups.
    test_groups = len({r["group"] for r in load_rows("test") if r["lag"] == 0 and r["gap"] <= ev.HOUR})
    se = report["versus_type"][winner]["se"] * np.sqrt(report["scored_groups"] / test_groups)
    report["power"] = dict(test_groups=test_groups, expected_se_percent=float(se),
                           smallest_gain_seen_80_percent_of_the_time=float(2.8 * se))
    write("development.json", report)
    print(json.dumps(tidy(report), indent=1))


# ---------------------------------------------------------------- the one test run

def locked_protocol() -> tuple[dict, str]:
    """The protocol as committed. Refuses to go on if it has uncommitted changes."""
    git = lambda *a: subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
    if git("status", "--porcelain", "--", "protocol.json", "*.py"):
        raise SystemExit("commit protocol.json and the code before opening the test")
    return json.loads((ROOT / "protocol.json").read_text()), git("rev-parse", "HEAD")


def settings_for(name: str, protocol: dict) -> dict:
    p = dict(protocol["settings"])
    kind = name.replace("trees_", "")
    return {**p, **protocol["text_settings"].get(kind, {})}


def words_that_matter(d: dict, y: np.ndarray, rows: np.ndarray, p: dict, top: int = 12) -> dict:
    """Weights of a last fit on everything, for description only."""
    keep: dict = {}
    models.fit_predict("tfidf", d, rows, rows[:1], y, p, keep)
    a, b, _ = keep["sizes"]
    kinds = dict(zip([*ev.TYPES, "okx", "log_number_of_coins"], (float(v) for v in keep["beta"][a:a + b])))
    block = keep["block"]
    per_word = block.shrink.components_.T @ (keep["beta"][a + b:] / _spread(block, d, rows))
    names = block.words.get_feature_names_out()
    order = np.argsort(per_word)
    return dict(kinds=kinds, lower_depth=[[str(names[i]), float(per_word[i])] for i in order[:top]],
                higher_depth=[[str(names[i]), float(per_word[i])] for i in order[::-1][:top]])


def _spread(block, d: dict, rows: np.ndarray) -> np.ndarray:
    i = rows[d["event"][rows]]
    z, w = block._raw(d, i), d["weight"][i]
    return np.sqrt(np.average((z - np.average(z, axis=0, weights=w)) ** 2, axis=0, weights=w))


def test() -> None:
    if (REPORTS / "test.json").exists():
        raise SystemExit("reports/test.json exists: the test has already been opened")
    protocol, commit = locked_protocol()
    chosen = protocol["primary"]["text_model"]
    rows = [r for r in assign_periods(with_controls(ev.load()))]
    edges = TEST_MONTHS
    d = build(rows, protocol["primary"]["delay_seconds"])
    y = d["target"][:, 0]
    clear = d["clear"]
    scored = clear & d["event"] & (d["start"] >= DEV_END)
    run = lambda name, data=d, target=y, only=clear, e=edges: walk(name, data, e, target, settings_for(name, protocol), only)
    report: dict = dict(protocol_commit=commit, rows_lost=d["lost"], event_rows=int(scored.sum()),
                        groups=int(len(np.unique(d["group"][scored]))),
                        by_type={t: int((scored & (d["type"] == t)).sum()) for t in ev.TYPES})
    f = {name: run(name) for name in models.NAMES if name != "embedding" or d["embedding"] is not None}
    report["mse"] = {k: float(group_means(d, (y - v) ** 2, scored)[0].mean()) for k, v in f.items()}
    report["primary"] = compare(d, y, f["type"], f[chosen], scored)
    second = {"type over market": compare(d, y, f["market"], f["type"], scored),
              "market over mean": compare(d, y, f["mean"], f["market"], scored),
              "keywords over type": compare(d, y, f["type"], f["keywords"], scored),
              "trees: text over type": compare(d, y, f["trees_type"], f["trees_tfidf"], scored)}
    if "embedding" in f:
        second["embedding over type"] = compare(d, y, f["type"], f["embedding"], scored)
    for k, name in enumerate(ft.TARGETS[1:], 1):
        z = d["target"][:, k]
        second[f"{name}: text over type"] = compare(d, z, run("type", target=z), run(chosen, target=z), scored)
    for k, v in holm({k: v["p"] for k, v in second.items()}).items():
        second[k]["p_holm"] = v
    report["secondary"] = second

    fakes = []
    for seed in range(protocol["placebo_shuffles"]):
        g = shuffled(d, seed, clear)
        fakes.append(100 * (1 - group_means(g, (y - run(chosen, g)) ** 2, scored)[0].mean() / report["mse"]["type"]))
    report["placebo_shuffled"] = dict(runs=len(fakes), mean_gain=float(np.mean(fakes)),
                                      range_95=[float(q) for q in np.quantile(fakes, [0.025, 0.975])],
                                      share_at_least_as_good=float(np.mean(np.array(fakes) >= report["primary"]["gain_percent"])))
    s = shifted(d)
    use = s["clear"] & s["event"] & (s["start"] >= DEV_END)
    z = s["target"][:, 0]
    report["placebo_week_early"] = compare(s, z, run("type", s, z, s["clear"]), run(chosen, s, z, s["clear"]), use)

    checks = {}
    frozen = [DEV_END, TEST_END]
    checks["model frozen in June 2025"] = compare(d, y, run("type", e=frozen), run(chosen, e=frozen), scored)
    wide = np.ones(len(y), bool)
    checks["include notices with unclear times"] = compare(
        d, y, run("type", only=wide), run(chosen, only=wide), d["event"] & (d["start"] >= DEV_END))
    done = np.isin(np.arange(len(y)), np.flatnonzero(d["keywords"][:, ft.KEYWORD_NAMES.index("done")] > 0))
    update = d["keywords"][:, ft.KEYWORD_NAMES.index("update")] > 0
    plain = clear & ~done & ~update
    checks["drop completed, resumed and updated notices"] = compare(
        d, y, run("type", only=plain), run(chosen, only=plain), plain & d["event"] & (d["start"] >= DEV_END))
    for delay in protocol["delay_sensitivity_seconds"]:
        e = build(rows, delay)
        u = e["clear"] & e["event"] & (e["start"] >= DEV_END)
        v = e["target"][:, 0]
        checks[f"delay {delay} s"] = compare(e, v, run("type", e, v, e["clear"]), run(chosen, e, v, e["clear"]), u)
    report["sensitivity"] = checks
    report["event_study_depth"] = event_study(d, scored)
    report["event_study_volatility"] = event_study(d, scored, 1)
    report["path"] = depth_path(d, scored)
    report["order_cost"] = saving(d, f["type"], f[chosen], scored)
    report["weights"] = words_that_matter(d, y, np.flatnonzero(clear), settings_for(chosen, protocol))
    stated = [(ft.effective_time(r["title"] + " " + r["description"]), r["published"]) for r, u in zip(d["rows"], scored) if u]
    report["stated_effective_time"] = dict(rows=sum(a is not None for a, _ in stated),
                                           already_passed=sum(a is not None and a <= b for a, b in stated))
    write("test.json", report)
    order = np.flatnonzero(scored)
    lines = [json.dumps(dict(source=d["rows"][i]["source"], id=d["rows"][i]["id"], coin=d["rows"][i]["coin"],
                             kind=str(d["type"][i]), group=int(d["group"][i]), at=int(d["rows"][i]["at"]),
                             actual=round(float(y[i]), 5), **{k: round(float(v[i]), 5) for k, v in f.items()}))
             for i in order]
    (REPORTS / "test-forecasts.jsonl").write_text("\n".join(lines) + "\n")
    print(json.dumps(tidy({k: v for k, v in report.items() if k != "path"}), indent=1))


if __name__ == "__main__":
    {"dev": dev, "test": test}[sys.argv[1]]()
