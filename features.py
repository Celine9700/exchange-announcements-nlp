"""Inputs known at decision time, outcomes after it, and text turned into numbers."""
from __future__ import annotations

import datetime as dt
import re
from functools import lru_cache

import numpy as np

import events as ev
from market import path_for

MINUTE = 60_000
MARKET_COINS = ("BTCUSDT", "ETHUSDT")
NEED = 45  # minutes with data required in every hour-long window
MARKET_NAMES = ["depth_hour_vs_day", "depth_10m_vs_hour", "depth_change_yesterday", "market_depth_hour_vs_day",
                "market_change_yesterday", "log_depth_day", "log_vol_hour", "log_vol_day", "volume_hour_vs_day",
                "log_volume_day", "return_hour", "abs_return_hour", "abs_return_5m", "return_day", "bid_share",
                "market_return_hour", "market_log_vol_hour", "hour_sin", "hour_cos", "weekend"]
TARGETS = ["depth", "volatility", "volume", "abs_return", "return"]


@lru_cache(maxsize=64)
def day_array(symbol: str, day: str):
    path = path_for(symbol, day)
    return np.load(path) if path.exists() else None


def minutes(symbol: str, start: int, stop: int) -> np.ndarray | None:
    """Rows for absolute UTC minutes start..stop-1, or None if a day file is missing."""
    parts, at = [], start
    while at < stop:
        array = day_array(symbol, ev.day_of(at * MINUTE))
        if array is None:
            return None
        first = at % 1440
        take = min(1440 - first, stop - at)
        parts.append(array[first:first + take])
        at += take
    return np.concatenate(parts).astype(np.float64)


def decision_minute(at: int, delay_s: int) -> int:
    """First whole minute that starts at or after the announcement plus the assumed delay."""
    return -((-(at + delay_s * 1000)) // MINUTE)


def mean_log(x: np.ndarray, need: int) -> float:
    good = np.isfinite(x) & (x > 0)
    return float(np.log(x[good]).mean()) if good.sum() >= need else np.nan


def log_vol(close: np.ndarray, need: int) -> float:
    r = np.diff(np.log(close))
    r = r[np.isfinite(r)]
    return float(0.5 * np.log(np.mean(r**2) + 1e-10)) if len(r) >= need else np.nan


def past(block: np.ndarray) -> dict:
    """Summary of the 25 hours before the decision. `block` has exactly 1,500 rows."""
    assert len(block) == 1500
    depth, close, volume = block[:, 0], block[:, 6], block[:, 7]
    share = block[-60:, 1]
    hour, day = mean_log(depth[-60:], NEED), mean_log(depth[-1440:], 1080)

    def back(k: int) -> float:
        return float(np.log(close[-1] / close[-1 - k]))

    v1, v24 = np.nansum(volume[-60:]), np.nansum(volume[-1440:])
    return dict(before=hour, day=day, ten=mean_log(depth[-10:], 6) - hour,
                yesterday=mean_log(depth[60:120], NEED) - mean_log(depth[:60], NEED),
                vol1=log_vol(close[-61:], NEED), vol24=log_vol(close[-1440:], 1080),
                volume1=float(np.log(v1 + 1) - np.log(v24 / 24 + 1)), volume24=float(np.log(v24 + 1)),
                r1=back(60), r5=back(5), r24=back(1440),
                share=float(np.nanmean(share)) if np.isfinite(share).any() else np.nan)


def future(block: np.ndarray, before: float, last: float) -> dict:
    """Outcomes in the hour from the decision on. `block` has exactly 60 rows."""
    assert len(block) == 60
    close = np.concatenate([[last], block[:, 6]])
    return dict(depth=mean_log(block[:, 0], NEED) - before, volatility=log_vol(close, NEED),
                volume=float(np.log(np.nansum(block[:, 7]) + 1)), ret=float(np.log(block[-1, 6] / last)))


def inputs(symbol: str, at: int, delay_s: int) -> tuple[np.ndarray, dict] | None:
    """The market inputs. Reads nothing at or after the decision minute."""
    d = decision_minute(at, delay_s)
    blocks = [minutes(s, d - 1500, d) for s in (symbol, *MARKET_COINS)]
    if any(b is None for b in blocks):
        return None
    c, *m = [past(b) for b in blocks]

    def avg(k: str) -> float:
        return float(np.mean([x[k] for x in m]))

    when = dt.datetime.fromtimestamp(d * 60, dt.UTC)
    angle = 2 * np.pi * (when.hour + when.minute / 60) / 24
    x = np.array([c["before"] - c["day"], c["ten"], c["yesterday"], avg("before") - avg("day"), avg("yesterday"),
                  c["day"], c["vol1"], c["vol24"], c["volume1"], c["volume24"], c["r1"], abs(c["r1"]), abs(c["r5"]),
                  c["r24"], c["share"], avg("r1"), avg("vol1"), np.sin(angle), np.cos(angle), when.weekday() >= 5])
    return x, dict(d=d, before=[c["before"], *(p["before"] for p in m)], last=[b[-1, 6] for b in blocks])


def outcomes(symbol: str, state: dict) -> np.ndarray | None:
    """Depth, volatility, volume, absolute return and return over the next hour.

    Depth and return are measured against the average of BTC and ETH. Returns are in bp.
    """
    out = []
    for s, before, last in zip((symbol, *MARKET_COINS), state["before"], state["last"]):
        block = minutes(s, state["d"], state["d"] + 60)
        if block is None:
            return None
        out.append(future(block, before, last))
    c, b, e = out
    ret = 1e4 * (c["ret"] - (b["ret"] + e["ret"]) / 2)
    return np.array([c["depth"] - (b["depth"] + e["depth"]) / 2, c["volatility"], c["volume"], abs(ret), ret])


# ---------------------------------------------------------------- text

COIN_WORD = "acoin"
KEYWORDS = {
    "postpone": r"postpon|delay|on hold", "done": r"complet|resum|successful|resolved|has listed",
    "suspend": r"suspen|halt", "migration": r"migrat|swap and|rebrand|redenominat", "fork": r"hard ?fork",
    "zone": r"innovation zone", "premarket": r"pre-?market", "margin": r"margin", "collateral": r"collateral|loan",
    "spot": r"\bspot\b", "coin_margined": r"usd-margined|crypto-margined|coin-margined|x-perp",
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
    text = re.sub(r"\bX-Perps?\b", "xperp", text).replace("USD\u24c8", "USD")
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
