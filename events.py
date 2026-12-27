"""Turn announcements into events: which coins, what kind, and which copies belong together."""
from __future__ import annotations

import datetime as dt
import json
import re
from collections import defaultdict

from store import DATA, ROOT, connect

HOUR = 3_600_000
DAY = 24 * HOUR
QUOTES = r"(?:USDT|USDC|USDE|USD|PERP|EUR|BTC|ETH|USDⓈ)"
KINDS = {
    "bybit": {"new_crypto", "delistings", "maintenance_updates"},
    "okx": {"announcements-new-listings", "announcements-delistings", "announcements-others",
            "announcements-trading-updates", "announcements-api",
            "announcements-deposit-withdrawal-suspension-resumption"},
}
# Products that are not trading or network changes.
SKIP = re.compile(r"\bconvert\b|byvotes|savings|\bearn\b(?!.*(perpetual|margin))|dual investment|dual asset|"
                  r"discount buy|staking|\bweb3\b|\bIDO\b|launchpool|launchpad|bybit alpha|copy trading|"
                  r"airdrop|\bcard\b|\bp2p\b|terms & conditions|trading bot|competition|\bMT5\b|equity|equities|"
                  r"tradfi", re.I)
PERP = re.compile(r"perp|future|contract|swaps\b|\bX-Perps", re.I)
TYPES = ["delist_perp", "delist_other", "list_perp", "list_other", "risk", "network"]
FAMILY = {"delist_perp": "delist", "delist_other": "delist", "list_perp": "list", "list_other": "list",
          "risk": "risk", "network": "network"}
# Capital-letter words that are also tickers. These count only next to a quote currency,
# in brackets, or inside a list of other tickers.
# Bitcoin and ether are the market yardstick, and USDC is a dollar, so none is an event coin.
MARKET = {"BTC", "ETH", "USDC"}
WORDS = set("AI API APR APY ETF NFT DEX CEX VIP UTC NEW ALL AND FOR THE TO IN ON OF AT IS IT OR BY AN AS BE "
            "WE US ME ID IP GAS ONE SUN HOT NOT HIGH OPEN HOME TRADE PORTAL PEOPLE BOND ZONE TOP UP GO "
            "USDT USDC USD USDE EUR UTA OKX OKB BYBIT TIA2 NOW LIVE ALPHA SPOT MOVE SAFE REAL PUMP BIG TIME "
            "MAIN TURBO CASH GAME LINK2 POWER PLAY FUN WIN KEY RED".split())
ALIAS = {"LUNA2": "LUNA", "BEAMX": "BEAM", "RONIN": "RON", "DODOX": "DODO", "XBT": "BTC"}


def base_name(ticker: str) -> str:
    """Drop the size prefix or suffix exchanges put on tiny coins, such as 1000PEPE or SHIB1000."""
    ticker = re.sub(r"^(10{3,7}|1M)(?=[A-Z])", "", ticker)
    ticker = re.sub(r"(?<=[A-Z]{3})1000$", "", ticker)
    return ALIAS.get(ticker, ticker)


def coin_table() -> dict[str, dict]:
    """Coin name to Binance symbol and the days its depth files exist. Tokenised shares are left out."""
    return json.loads((ROOT / "coins.json").read_text())


def build_coin_table() -> None:
    cover = json.loads((DATA / "coverage.json").read_text())
    info = json.loads((DATA / "exinfo.json").read_text())
    kind = {s["symbol"]: s["underlyingType"] for s in info["symbols"]}
    table = {}
    for symbol, days in cover.items():
        if not days or kind.get(symbol, "COIN") != "COIN":
            continue
        name = base_name(symbol[:-4])
        have = set(days)
        start, end = dt.date.fromisoformat(days[0]), dt.date.fromisoformat(days[-1])
        gaps = [str(start + dt.timedelta(i)) for i in range((end - start).days + 1)
                if str(start + dt.timedelta(i)) not in have]
        entry = dict(symbol=symbol, first=days[0], last=days[-1], gaps=gaps)
        table.setdefault(name, []).append(entry)
    (ROOT / "coins.json").write_text(json.dumps(dict(sorted(table.items())), separators=(",", ":")))
    print(len(table), "coins;", sum(s not in kind for s in cover), "symbols missing from exchange info")


def day_of(ms: int) -> str:
    return dt.datetime.fromtimestamp(ms / 1000, dt.UTC).strftime("%Y-%m-%d")


def live_symbol(table: dict, name: str, ms: int) -> str | None:
    """Binance symbol trading since at least two days before, with files on every day we need."""
    need = [day_of(ms + k * DAY) for k in (-2, -1, 0)] + [day_of(ms + 8 * HOUR)]
    for entry in table.get(name, []):
        if all(entry["first"] <= d <= entry["last"] and d not in entry["gaps"] for d in need):
            return entry["symbol"]
    return None


def extract(text: str, names) -> list[str]:
    """Coin names in order of appearance. `names` holds the names we may return."""
    found: dict[str, int] = {}

    # Dollar coins such as TUSD look like "T against USD".
    text = re.sub(r"\b(?:TUSD|FDUSD|PYUSD|RLUSD|BUSD|GUSD|SUSD|XUSD|USD1)\b", "stablecoin", text)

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


def classify(source: str, kind: str, title: str) -> str | None:
    if kind not in KINDS[source] or SKIP.search(title):
        return None
    low = title.lower()
    perp = bool(PERP.search(title))
    if re.search(r"delist|discontinu|offline|removal of|closure", low):
        return "delist_perp" if perp else "delist_other"
    if re.search(r"risk limit|position tier|leverage adjust|margin tier|margin ratio|collateral|discount rate|funding|"
                 r"tick size|price limit|order quantit|order size|insurance fund|component|index|interest|"
                 r"margin requirement|minimum order", low):
        return "risk"
    if re.search(r"network|upgrade|deposit|withdraw|hard fork|hardfork|migration|mainnet|maintenance|rebrand|"
                 r"redenominat|token swap|contract swap", low):
        # "New listing ... deposit to win" is a listing.
        if not re.search(r"new listing|will list|to list", low):
            return "network"
    if re.search(r"\blist(s|ed|ing|ings)?\b|launch|now live|enable|available|introduc|new .*contract", low):
        return "list_perp" if perp else "list_other"
    return None


def group(events: list[dict], window: int = 72 * HOUR) -> None:
    """Give one group number to announcements that share a coin within `window`, chained.

    Any shared coin links two announcements, whatever their type, so a delisting on one
    exchange and its copy on another always land in the same group.
    """
    parent = list(range(len(events)))

    def root(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    last: dict[str, int] = {}
    for i in sorted(range(len(events)), key=lambda k: events[k]["published"]):
        for coin in events[i]["coins"]:
            j = last.get(coin)
            if j is not None and events[i]["published"] - events[j]["published"] <= window:
                parent[root(i)] = root(j)
            last[coin] = i
    names: dict[int, int] = {}
    for i in sorted(range(len(events)), key=lambda k: events[k]["published"]):
        events[i]["group"] = names.setdefault(root(i), len(names))


def first_mentions(events: list[dict], window: int = 72 * HOUR) -> list[dict]:
    """One row per coin and announcement, dropping later copies of the same coin and family."""
    seen: dict[tuple, int] = {}
    rows = []
    for e in sorted(events, key=lambda k: (k["published"], k["id"])):
        for coin in e["coins"]:
            key = (coin, FAMILY[e["type"]])
            before = seen.get(key)
            seen[key] = e["published"]
            if before is None or e["published"] - before > window:
                rows.append({**{k: v for k, v in e.items() if k != "coins"}, "coin": coin,
                             "n_coins": len(e["coins"])})
    return rows


def load(db=None) -> list[dict]:
    """Announcements about at least one live coin. Uses the first version of each text."""
    db = db or connect()
    table = coin_table()
    query = """select source, id, url, kind, title, description, time_a, time_b, published,
                      effective_start, sha256, first_receipt, backfill
               from versions where published >= 1672531200000 and time_b is not null
               qualify row_number() over (partition by source, id order by first_receipt, sha256) = 1
               order by published, id"""
    cursor = db.execute(query)
    columns = [c[0] for c in cursor.description]
    events = []
    for values in cursor.fetchall():
        e = dict(zip(columns, values))
        e["type"] = classify(e["source"], e["kind"], e["title"])
        if e["type"] is None:
            continue
        text = e["title"] + " \n " + e["description"]
        e["coins"] = [c for c in extract(text, table) if live_symbol(table, c, e["published"])]
        if not e["coins"]:
            continue
        # Without both times we cannot tell how stale the notice is.
        e["gap"] = None if e["time_a"] is None else abs(e["time_a"] - e["time_b"])
        events.append(e)
    group(events)
    return events


if __name__ == "__main__":
    build_coin_table()
