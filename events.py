"""Turn announcements into events: which coins, what kind, and which copies belong together."""
from __future__ import annotations

import re


QUOTES = r"(?:USDT|USDC|USDE|USD|PERP|EUR|BTC|ETH|USDⓈ)"


# Capital-letter words that are also tickers. These count only next to a quote currency,
# in brackets, or inside a list of other tickers.
# Bitcoin and ether are the market yardstick, and USDC is a dollar, so none is an event coin.
MARKET = {"BTC", "ETH", "USDC"}
WORDS = set("AI API APR APY ETF NFT DEX CEX VIP UTC NEW ALL AND FOR THE TO IN ON OF AT IS IT OR BY AN AS BE "
            "WE US ME ID IP GAS ONE SUN HOT NOT HIGH OPEN HOME TRADE PORTAL PEOPLE BOND ZONE TOP UP GO "
            "USDT USDC USD USDE EUR UTA OKX OKB BYBIT NOW LIVE ALPHA SPOT MOVE SAFE REAL PUMP BIG TIME "
            "MAIN TURBO CASH GAME POWER PLAY FUN WIN KEY RED".split())


ALIAS = {"LUNA2": "LUNA", "BEAMX": "BEAM", "RONIN": "RON", "DODOX": "DODO", "XBT": "BTC"}


def base_name(ticker: str) -> str:
    """Drop the size prefix or suffix exchanges put on tiny coins, such as 1000PEPE or SHIB1000."""
    ticker = re.sub(r"^(10{3,7}|1M)(?=[A-Z])", "", ticker)
    ticker = re.sub(r"(?<=[A-Z]{3})1000$", "", ticker)
    return ALIAS.get(ticker, ticker)


def extract(text: str, names) -> list[str]:
    """Coin names in order of appearance. `names` holds the names we may return."""
    found: dict[str, int] = {}

    # Dollar coins such as TUSD look like "T against USD".
    text = re.sub(r"\b(?:TUSD|FDUSD|PYUSD|BUSD|GUSD|SUSD)\b", "stablecoin", text)

    def add(raw: str, at: int) -> None:
        name = base_name(raw)
        if name in names and name not in MARKET:
            found[name] = min(at, found.get(name, at))

    # "WBTC" is not W against BTC, so BTC and ETH need a separator to count as a quote.
    for m in re.finditer(rf"\b([A-Z0-9]{{1,15}}?)(?:[/\-_]{QUOTES}|(?:USDT|USDC|USDE|USD|PERP)(?:PERP)?)\b", text):
        add(m.group(1), m.start(1))
    for m in re.finditer(r"\(\$?([A-Z0-9]{1,15})\)", text):
        add(m.group(1), m.start(1))
    # A run of capital tokens joined by commas, slashes or "and" is a list of tickers.
    token = r"\$?[A-Z0-9]*[A-Z][A-Z0-9]*(?:/USDT|/USDC|/USD)?"
    for m in re.finditer(rf"(?<![\w$]){token}(?:(?:\s*,\s*(?:and\s+|&\s*)?|\s*/\s*|\s+and\s+|\s*&\s*){token})*(?!\w)", text):
        parts = [p for p in re.finditer(token, m.group())]
        for p in parts:
            raw = p.group().lstrip("$").split("/")[0]
            alone = len(parts) == 1
            if alone and (len(raw) == 1 or raw in WORDS or raw.isdigit()):
                continue
            if not alone and raw in WORDS and all(q.group().split("/")[0] in WORDS for q in parts):
                continue
            add(raw, m.start() + p.start())
    # "Delisting of T": a short ticker straight after the verb.
    for m in re.finditer(r"(?:[Dd]iscontinuation\s+of|[Dd]elist(?:ing)?(?: of)?|[Ll]ist(?:ing)?(?: of)?|[Ll]aunch|[Ss]upport)\s+([A-Z0-9]{1,15})(?=\s*(?:$|as\b|spot|perp|margin|crypto|token|on\b))", text):
        add(m.group(1), m.start(1))
    return sorted(found, key=found.get)
