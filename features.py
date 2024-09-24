from __future__ import annotations

import datetime as dt
import re

import numpy as np

import events as ev


COIN_WORD = "acoin"
KEYWORDS = {
    "postpone": r"postpon|delay|on hold", "done": r"complet|resum|successful|resolved|has listed",
    "suspend": r"suspen|halt", "migration": r"migrat|swap and|rebrand|redenominat", "fork": r"hard ?fork",
    "zone": r"innovation zone", "premarket": r"pre-?market", "margin": r"margin", "collateral": r"collateral|loan",
    "spot": r"\bspot\b", "coin_margined": r"usd-margined|crypto-margined|coin-margined",
    "funding": r"funding", "risk_limit": r"risk limit|position tier", "tick": r"tick size|order quantit",
    "open_interest": r"open interest", "insurance": r"insurance fund", "update": r"\bupdate",
    "selected": r"selected|several|\.\.\.", "token_support": r"no longer support",
}
KEYWORD_NAMES = [*KEYWORDS, "log_leverage", "has_leverage", "log_hours_to_effective", "has_effective_time"]
DATE = re.compile(r"(?:at|from|until|on)\s+([A-Z][a-z]{2})[a-z]*\s+(\d{1,2}),\s*(\d{4}),?\s*(\d{1,2})(?::(\d{2}))?\s*([AP]M)")
MONTHS = {m: i for i, m in enumerate("Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec".split(), 1)}


def effective_time(text: str) -> int | None:
    """First date and hour written in the text (UTC), as epoch milliseconds."""
    m = DATE.search(text)
    if not m or m.group(1) not in MONTHS:
        return None
    hour = int(m.group(4)) % 12 + (12 if m.group(6) == "PM" else 0)
    try:
        when = dt.datetime(int(m.group(3)), MONTHS[m.group(1)], int(m.group(2)), hour, int(m.group(5) or 0),
                           tzinfo=dt.UTC)
    except ValueError:
        return None
    return int(when.timestamp() * 1000)


def keyword_row(text: str, at: int) -> list[float]:
    low = text.lower()
    flags = [float(bool(re.search(p, low))) for p in KEYWORDS.values()]
    lever = re.search(r"up\s+to\s+(\d+(?:\.\d+)?)x", low)
    when = effective_time(text)
    hours = (when - at) / ev.HOUR if when else 0.0
    return flags + [float(np.log(float(lever.group(1)))) if lever else 0.0, float(bool(lever)),
                    float(np.log1p(min(max(hours, 0.0), 24 * 30))), float(when is not None)]
