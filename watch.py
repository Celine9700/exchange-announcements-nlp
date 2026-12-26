"""Log when an announcement, or an edit to one, first becomes visible to us.

Past receipt times cannot be recovered, so the study assumes a delay. Leaving this
running builds the real record. It checks the newest page of each exchange and writes
only versions it has not seen, to its own database.

    python watch.py --minutes 5 --every 20
"""
from __future__ import annotations

import argparse
import json
import time

from store import BYBIT, DATA, OKX, connect, fetch, now_ms, parse_bybit, parse_okx, save


def poll(db, backfill: bool, get=fetch) -> list[dict]:
    """One look at each exchange. A failure is logged and the other exchange still runs."""
    fresh = []
    for name, url, parse in (("bybit", BYBIT, parse_bybit), ("okx", OKX, lambda p: parse_okx(p)[0])):
        try:
            payload = json.loads(get(url.format(1)))
            received = now_ms()  # after the reply arrived, never before
            fresh += save(db, parse(payload), received, backfill)
        except Exception as error:
            print(f"{name}: {type(error).__name__}, will try again", flush=True)
    return fresh


def main() -> None:
    args = argparse.ArgumentParser()
    args.add_argument("--minutes", type=float, default=5)
    args.add_argument("--every", type=float, default=20, help="seconds between looks")
    args = args.parse_args()
    db = connect(DATA / "watch.duckdb")
    # The first look shows what was already there, so its receipt times mean nothing.
    empty = db.execute("select count(*) from versions").fetchone()[0] == 0
    looks, end = 0, time.monotonic() + args.minutes * 60
    while time.monotonic() < end:
        fresh = poll(db, backfill=empty and looks == 0)
        looks += 1
        for row in fresh:
            if not row["backfill"]:
                late = (row["first_receipt"] - row["published"]) / 1000
                print(f"{row['source']} {row['id']} seen {late:.0f} s after its stated time", flush=True)
        time.sleep(max(0.0, min(args.every, end - time.monotonic())))
    total, real = db.execute("select count(*), count(*) filter (not backfill) from versions").fetchone()
    print(f"{looks} looks, {total} versions stored, {real} with a real receipt time")


if __name__ == "__main__":
    main()
