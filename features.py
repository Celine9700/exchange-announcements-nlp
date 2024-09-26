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


def mask(text: str, names) -> str:
    """Hide coin names, dates and numbers so a model cannot simply remember a coin or a month."""
    text = text.replace("USD\u24c8", "USD")
    text = re.sub(r"\b[A-Z0-9]{1,15}?[/\-_]?(?:USDT|USDC|USDE|USD|PERP)(?:PERP)?\b", COIN_WORD, text)
    text = re.sub(r"\(\$?[A-Z0-9]{1,15}\)", COIN_WORD, text)

    def hide(m: re.Match) -> str:
        word = m.group()
        if word in ev.WORDS or word.isdigit():
            return word
        return COIN_WORD if len(word) > 1 or ev.base_name(word) in names else word

    text = re.sub(r"\b[A-Z0-9]+\b", hide, text)
    # "Support ZetaChain (ZETA)" also gives the coin away by its project name.
    text = re.sub(rf"\b([Ss]upport|[Ll]ist|of)\s+(?:[A-Z][\w.&'-]*\s+){{1,3}}{COIN_WORD}", rf"\1 {COIN_WORD}", text)
    text = re.sub(r"\b(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\b\.?", "month", text)
    text = re.sub(r"v?\d[\d.,:]*(?:AM|PM|x)?", " num ", text)
    text = re.sub(rf"{COIN_WORD}(?:[\s,&]*(?:and\s+)?{COIN_WORD})+", COIN_WORD + " list", text)
    return re.sub(r"\s+", " ", text).strip().lower()
