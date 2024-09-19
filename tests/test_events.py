import pytest

import events as ev


NAMES = {"PEPE", "SHIB", "ATOM", "T", "BNT", "PAXG", "W", "JST", "GAS", "HNT", "ALPHA", "LUNA", "AI", "BTC"}


@pytest.mark.parametrize("text, coins", [
    ("Delisting of 1000PEPEUSDT Perpetual Contract", ["PEPE"]),
    ("SHIB1000USDT funding change", ["SHIB"]),
    ("Support for Cosmos (ATOM) v1.2 upgrade", ["ATOM"]),
    ("Delisting of BNT, PAXG, and T", ["BNT", "PAXG", "T"]),
    ("To delist WBTC and JST pairs", ["JST"]),               # W is not quoted in BTC here
    ("Discount rates for TUSD change", []),                  # a dollar coin, not T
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
    return dict(id=str(i), published=hours * ev.HOUR, coins=coins, source=source, type=kind)


def test_copies_share_a_group_and_only_the_first_counts():
    e = [notice(0, 0, ["A"]), notice(1, 30, ["A", "B"], "okx"), notice(2, 90, ["B"], "okx", "risk"),
         notice(3, 500, ["A"]), notice(4, 1, ["C"])]
    ev.group(e)
    assert e[0]["group"] == e[1]["group"] == e[2]["group"]  # chained through B
    assert len({e[0]["group"], e[3]["group"], e[4]["group"]}) == 3
    rows = [(r["id"], r["coin"]) for r in ev.first_mentions(e)]
    assert ("1", "A") not in rows and ("1", "B") in rows and ("2", "B") in rows and ("3", "A") in rows
