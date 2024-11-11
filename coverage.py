"""List which Binance USDT perpetual depth and candle files exist, by coin and day.

Only file names and sizes are read here, never prices or depth.
"""
from __future__ import annotations

import json
import re
import urllib.parse
from concurrent.futures import ThreadPoolExecutor

from store import DATA, fetch

LIST = "https://s3-ap-northeast-1.amazonaws.com/data.binance.vision?delimiter=/&prefix={}&marker={}"


def pages(prefix: str):
    marker = ""
    while True:
        text = fetch(LIST.format(urllib.parse.quote(prefix), urllib.parse.quote(marker))).decode()
        yield text
        found = re.search(r"<NextMarker>([^<]+)</NextMarker>", text)
        if "<IsTruncated>true" not in text or not found:
            return
        marker = found.group(1)


def symbols(kind: str) -> list[str]:
    prefix = f"data/futures/um/daily/{kind}/"
    names = set()
    for text in pages(prefix):
        names.update(re.findall(rf"<Prefix>{prefix}([^/<]+)/</Prefix>", text))
    return sorted(n for n in names if re.fullmatch(r"[A-Z0-9]+USDT", n))


def days(kind: str, symbol: str) -> list[str]:
    middle = "1m/" if kind == "klines" else ""
    prefix = f"data/futures/um/daily/{kind}/{symbol}/{middle}"
    found = []
    for text in pages(prefix):
        found += re.findall(r"<Key>[^<]*?(\d{4}-\d{2}-\d{2})\.zip</Key>", text)
    return sorted(set(found))


def main() -> None:
    names = symbols("bookDepth")
    print(len(names), "symbols with depth files", flush=True)
    with ThreadPoolExecutor(8) as pool:
        depth = dict(zip(names, pool.map(lambda s: days("bookDepth", s), names)))
    DATA.mkdir(exist_ok=True)
    (DATA / "coverage.json").write_text(json.dumps(depth))
    print(sum(map(len, depth.values())), "coin-days,",
          min(v[0] for v in depth.values() if v), max(v[-1] for v in depth.values() if v))


if __name__ == "__main__":
    main()
