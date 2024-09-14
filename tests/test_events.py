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
