import numpy as np
import pytest
from sklearn.linear_model import Ridge

import encoder
import events as ev
import features as ft
import market
import models
import study

DAY0 = 20_100  # days since 1970


@pytest.fixture
def archive(tmp_path, monkeypatch):
    """Made-up minute files for one coin, BTC and ETH, used only to test the plumbing."""
    monkeypatch.setattr(market, "FOLDER", tmp_path)
    rng = np.random.default_rng(0)
    for symbol in ("AUSDT", *ft.MARKET_COINS):
        for k in range(4):
            price = 100 * np.exp(np.cumsum(rng.normal(0, 1e-3, 1440)))
            block = np.column_stack([rng.lognormal(12, .1, 1440), np.full(1440, .5), np.full(1440, 2),
                                     price, price, price, price, rng.lognormal(8, 1, 1440)]).astype(np.float32)
            path = market.path_for(symbol, ev.day_of((DAY0 + k) * ev.DAY))
            path.parent.mkdir(exist_ok=True)
            np.save(path, block)
    ft.day_array.cache_clear()
    yield tmp_path
    ft.day_array.cache_clear()


def test_changing_the_future_moves_outcomes_but_not_inputs(archive):
    at = (DAY0 + 2) * ev.DAY + 10 * ev.HOUR + 12_345
    x, state = ft.inputs("AUSDT", at, 60)
    y = ft.outcomes("AUSDT", state)
    assert state["d"] * 60_000 >= at + 60_000 and (state["d"] - 1) * 60_000 < at + 60_000
    for symbol in ("AUSDT", *ft.MARKET_COINS):
        path = market.path_for(symbol, ev.day_of(at))
        block = np.load(path)
        block[state["d"] % 1440:] *= 3
        np.save(path, block)
    ft.day_array.cache_clear()
    x2, state2 = ft.inputs("AUSDT", at, 60)
    assert np.array_equal(x, x2) and state == state2
    assert not np.allclose(y, ft.outcomes("AUSDT", state2))


def test_depth_outcome_by_hand():
    def block(level):
        b = np.full((60, 8), 100.0)
        b[:, 0] = level
        return b
    got = ft.future(block(50.0), np.log(100.0), 100.0)
    assert got["depth"] == pytest.approx(np.log(0.5)) and got["ret"] == 0


def test_candles_in_milliseconds_and_microseconds_agree():
    day = "2025-01-02"
    start = int(np.datetime64(day, "ms").astype(np.int64))
    ms = "".join(f"{start + m * 60_000},1,2,0.5,{1 + m},9,0,77,1,1,1,0\n" for m in (0, 5)).encode()
    us = "".join(f"{(start + m * 60_000) * 1000},1,2,0.5,{1 + m},9,0,77,1,1,1,0\n" for m in (0, 5)).encode()
    head = b"open_time,open,high,low,close,volume,close_time,quote_volume,count,a,b,ignore\n"
    a, b, c = (market.candle_minutes(x, day) for x in (ms, us, head + ms))
    assert np.array_equal(a, b, equal_nan=True) and np.array_equal(a, c, equal_nan=True)
    assert a[5, 3] == 6 and a[5, 4] == 77 and np.isnan(a[1]).all()


def test_depth_file_formats():
    for one in ("1", "1.00"):
        csv = (f"timestamp,percentage,depth,notional\n2025-01-02 00:03:08,-{one},5,60.0\n"
               f"2025-01-02 00:03:08,{one},5,40.0\n2025-01-02 00:03:08,2,9,999\n").encode()
        a = market.depth_minutes(csv, "2025-01-02")
        assert a[3, 0] == 100 and a[3, 1] == pytest.approx(.6) and a[:, 2].sum() == 1


def toy(n=240, seed=0):
    """Made-up rows: three per group, one event and two controls."""
    rng = np.random.default_rng(seed)
    group = np.repeat(np.arange(n // 3), 3)
    event = np.tile([True, False, False], n // 3)
    words = np.array(["list spot pair", "risk limit change", "network upgrade notice", "tick size change"], object)
    pick = rng.integers(0, 4, n // 3).repeat(3)
    d = dict(group=group, event=event, start=group * ev.DAY, end=group * ev.DAY + ev.HOUR,
             market=rng.normal(size=(n, 20)), text=words[pick], type=np.array(ev.TYPES)[pick % 3],
             source=np.where(pick > 1, "okx", "bybit"), n_coins=np.ones(n),
             keywords=rng.normal(size=(n, 5)), embedding=rng.normal(size=(n, 16)), target=rng.normal(size=(n, 5)))
    d["weight"] = study.weights(d)
    return d


SET = dict(control_weight=1.0, market_penalty=30, type_penalty=10, text_penalty=30, text_size=3, trees=5)


@pytest.mark.parametrize("name", models.NAMES)
def test_later_rows_cannot_change_earlier_forecasts(name):
    d = toy()
    y = d["target"][:, 0]
    edges = [40 * ev.DAY, 60 * ev.DAY, 80 * ev.DAY]
    use = np.ones(len(y), bool)
    a = study.walk(name, d, edges, y, SET, use)
    late = d["group"] >= 60
    changed = {k: v.copy() for k, v in d.items()}
    changed["market"][late] += 5
    changed["text"][late] = "something else entirely new"
    changed["keywords"][late] = changed["embedding"][late] = 9.0
    b = study.walk(name, changed, edges, np.where(late, y + 100, y), SET, use)
    early = d["event"] & (d["group"] >= 40) & ~late
    assert np.isfinite(a[early]).all() and np.array_equal(a[early], b[early])
    # Within a period, an outcome being forecast must not matter either.
    c = study.walk(name, d, edges, np.where(late, y + 100, y), SET, use)
    assert np.array_equal(a[early | late], c[early | late], equal_nan=True)


def test_control_hours_get_no_text_and_no_kind():
    d = toy()
    rows = np.arange(len(d["group"]))
    block = models.TextBlock("tfidf", 3).fit(d, rows)
    assert not block(d, rows)[~d["event"]].any() and not models.type_matrix(d, rows)[~d["event"]].any()


def test_ridge_matches_scikit_learn():
    rng = np.random.default_rng(3)
    x, y, w = rng.normal(size=(80, 6)), rng.normal(size=80), rng.uniform(.1, 2, 80)
    ours, _ = models.ridge(x, y, w, np.full(6, 7.0))
    assert np.allclose(ours(x), Ridge(alpha=7.0).fit(x, y, sample_weight=w).predict(x))


def test_groups_never_cross_the_test_line():
    def row(group, at, lag=0):
        return dict(group=group, published=at, lag=lag, at=at - lag * ev.DAY)
    rows = [row(1, study.DEV_END - ev.DAY), row(2, study.DEV_END - ev.HOUR), row(3, study.DEV_END - 30 * ev.HOUR),
            row(3, study.DEV_END + ev.HOUR), row(4, study.DEV_END), row(4, study.DEV_END, 7), row(5, study.TEST_END)]
    got = {(r["group"], r["period"]) for r in study.assign_periods(rows)}
    assert got == {(1, "dev"), (4, "test")}


def test_shuffle_keeps_kind_and_never_mixes_periods():
    d = toy()
    d["start"] = np.where(d["group"] < 40, study.DEV_END - ev.DAY, study.DEV_END + ev.DAY)
    d["rows"] = [dict(source="s", id=str(g)) for g in d["group"]]
    d["text"] = np.array([f"{t} {s}" for t, s in zip(d["type"], d["start"])], object)
    s = study.shuffled(d, 1, np.ones(len(d["group"]), bool))
    assert (s["text"] == d["text"]).all() and not np.array_equal(s["embedding"], d["embedding"])


def test_no_encoder_when_offline(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(encoder, "DATA", tmp_path)
    assert encoder.embed(["a notice"], offline=True) is None
    assert "leaving it out" in capsys.readouterr().out


def test_text_hides_coins_dates_and_numbers():
    text = ft.mask("Support ZetaChain (ZETA) v2.1 and 1000PEPEUSDT on Aug 18, 2025, 9:00AM UTC", {"ZETA", "PEPE"})
    assert not any(w in text for w in ("zeta", "pepe", "aug", "2025", "2.1"))


def test_contract_name_x_perp_is_not_the_coin_x():
    assert ft.mask("To list ATOMUSD X-Perp", {"ATOM", "X"}) == "to list acoin xperp"


def test_written_time_is_read_as_utc():
    assert ft.effective_time("Delisting at Jan 2, 2025, 9:30PM UTC") == 1_735_853_400_000
    assert ft.effective_time("no date here") is None


def test_holm_by_hand():
    assert study.holm({"a": .01, "b": .04, "c": .03}) == pytest.approx({"a": .03, "c": .06, "b": .06})
