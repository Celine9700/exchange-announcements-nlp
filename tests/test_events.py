import pytest

import events as ev
import store

NAMES = {"PEPE", "SHIB", "ATOM", "T", "BNT", "PAXG", "W", "JST", "IP", "GAS", "H", "HNT", "ALPHA", "LUNA", "AI", "BTC"}
T0 = 1_740_000_000_000


@pytest.mark.parametrize("text, coins", [
    ("Delisting of 1000PEPEUSDT Perpetual Contract", ["PEPE"]),
    ("SHIB1000USDT funding change", ["SHIB"]),
    ("Support for Cosmos (ATOM) v1.2 upgrade", ["ATOM"]),
    ("Delisting of BNT, PAXG, and T", ["BNT", "PAXG", "T"]),
    ("To delist WBTC and JST pairs", ["JST"]),               # W is not quoted in BTC here
    ("Discount rates for TUSD change", []),                  # a dollar coin, not T
    ("Discontinuation of  IP  as Collateral", ["IP"]),
    ("Discontinuation of H, HNT as collateral", ["H", "HNT"]),
    ("Network fees: GAS costs explained", []),               # a word, not the coin
    ("OKX to list AI/USDT for spot", ["AI"]),
    ("BTC and ATOM futures", ["ATOM"]),                      # bitcoin is the yardstick
    ("Scheduled system maintenance", []),
])
def test_extraction(text, coins):
    assert ev.extract(text, NAMES) == coins


@pytest.mark.parametrize("title, kind", [
    ("Delisting of AUSDT Perpetual Contract", "delist_perp"), ("Delisting of A and B", "delist_other"),
    ("New Listing: AUSDT Perpetual Contract, with up to 25x leverage", "list_perp"),
    ("Risk Limit Adjustment for AUSDT Perpetual Contract", "risk"),
    ("Bybit to Support A (A) v2 Network Upgrade", "network"), ("Bybit Card cashback", None),
])
def test_kinds(title, kind):
    source_kind = {"delist_perp": "delistings", "delist_other": "delistings", "list_perp": "new_crypto"}
    assert ev.classify("bybit", source_kind.get(kind, "maintenance_updates"), title) == kind
    assert ev.classify("bybit", "latest_activities", title) is None


def notice(i, hours, coins, source="bybit", kind="delist_perp"):
    return dict(id=str(i), published=T0 + hours * ev.HOUR, coins=coins, source=source, type=kind)


def test_copies_share_a_group_and_only_the_first_counts():
    e = [notice(0, 0, ["A"]), notice(1, 30, ["A", "B"], "okx"), notice(2, 90, ["B"], "okx", "risk"),
         notice(3, 500, ["A"]), notice(4, 1, ["C"])]
    ev.group(e)
    assert e[0]["group"] == e[1]["group"] == e[2]["group"]  # chained through B
    assert len({e[0]["group"], e[3]["group"], e[4]["group"]}) == 3
    rows = [(r["id"], r["coin"]) for r in ev.first_mentions(e)]
    assert ("1", "A") not in rows and ("1", "B") in rows and ("2", "B") in rows and ("3", "A") in rows


def bybit(**change):
    item = dict(title="Delisting of A", description="", type={"key": "delistings"}, tags=[],
                url="https://x/en/a-notice/", dateTimestamp=T0, publishTime=T0 + 60_000,
                startDateTimestamp=0, endDateTimestamp=1_047_808_800_000)
    return dict(retCode=0, result=dict(list=[{**item, **change}]))


def test_later_time_is_used_and_units_are_checked():
    row = store.parse_bybit(bybit())[0]
    assert row["published"] == T0 + 60_000 and row["effective_end"] is None
    assert store.parse_bybit(bybit(dateTimestamp=T0 + 90_000))[0]["published"] == T0 + 90_000
    assert store.parse_bybit(bybit(publishTime=None))[0]["time_a"] is None
    for wrong in (T0 // 1000, T0 * 1000):
        with pytest.raises(ValueError):
            store.parse_bybit(bybit(publishTime=wrong))


def test_an_edit_adds_a_version_and_keeps_the_first():
    db = store.connect(":memory:")
    assert len(store.save(db, store.parse_bybit(bybit()), 10, False)) == 1
    assert store.save(db, store.parse_bybit(bybit()), 20, False) == []
    assert len(store.save(db, store.parse_bybit(bybit(title="Delisting of A postponed")), 30, False)) == 1
    assert db.execute("select first_receipt from versions order by 1").fetchall() == [(10,), (30,)]


def test_watch_survives_one_exchange_failing(capsys):
    import json

    import watch
    db = store.connect(":memory:")

    def get(url):
        if "okx" in url:
            raise OSError("down")
        return json.dumps(bybit()).encode()

    before = store.now_ms()
    rows = watch.poll(db, False, get)
    assert len(rows) == 1 and rows[0]["first_receipt"] >= before and "okx" in capsys.readouterr().out
