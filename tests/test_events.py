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
