"""Turn announcements into events: which coins, what kind, and which copies belong together."""
from __future__ import annotations

import re


ALIAS = {"LUNA2": "LUNA", "BEAMX": "BEAM", "RONIN": "RON", "DODOX": "DODO", "XBT": "BTC"}


def base_name(ticker: str) -> str:
    """Drop the size prefix or suffix exchanges put on tiny coins, such as 1000PEPE or SHIB1000."""
    ticker = re.sub(r"^(10{3,7}|1M)(?=[A-Z])", "", ticker)
    ticker = re.sub(r"(?<=[A-Z]{3})1000$", "", ticker)
    return ALIAS.get(ticker, ticker)
