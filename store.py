"""Fetch exchange announcements and keep every version with the time we first saw it.

Each distinct text of an announcement is one row. A later edit adds a row with a new
hash instead of overwriting the old one. All times are UTC epoch milliseconds.
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import duckdb

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
AGENT = "announcement-research/1.0"
BYBIT = "https://api.bybit.com/v5/announcements/index?locale=en-US&limit=20&page={}"
OKX = "https://www.okx.com/api/v5/support/announcements?page={}"

SCHEMA = """
create table if not exists versions (
  source varchar, id varchar, url varchar, kind varchar, tags varchar,
  title varchar, description varchar,
  time_a bigint,          -- bybit publishTime, okx pTime
  time_b bigint,          -- bybit dateTimestamp, okx businessPTime
  published bigint,       -- the later of the two
  effective_start bigint, effective_end bigint,
  sha256 varchar, first_receipt bigint, backfill boolean,
  primary key (source, id, sha256))
"""


def fetch(url: str, tries: int = 6) -> bytes:
    """GET with a generic agent, backing off on rate limits and server errors."""
    for attempt in range(tries):
        try:
            request = urllib.request.Request(url, headers={"User-Agent": AGENT})
            with urllib.request.urlopen(request, timeout=60) as reply:
                return reply.read()
        except urllib.error.HTTPError as error:
            if error.code not in (403, 429, 500, 502, 503, 504) or attempt == tries - 1:
                raise
        except (urllib.error.URLError, TimeoutError, ConnectionError):
            if attempt == tries - 1:
                raise
        time.sleep(2.0 * 2**attempt)
    raise RuntimeError("unreachable")


def check_ms(value) -> int:
    """Return an epoch in milliseconds, or fail if the unit is clearly something else."""
    value = int(value)
    if not 1_500_000_000_000 <= value <= 2_000_000_000_000:
        raise ValueError(f"not epoch milliseconds: {value}")
    return value


def optional_ms(value) -> int | None:
    return check_ms(value) if value not in (None, "", 0, "0") else None


def effective_ms(value) -> int | None:
    """Like optional_ms, but a mistyped date (one item says 2003) becomes missing."""
    try:
        return optional_ms(value)
    except ValueError:
        return None


def digest(title: str, description: str) -> str:
    return hashlib.sha256(f"{title}\n{description}".encode()).hexdigest()


def slug(url: str) -> str:
    return url.rstrip("/").rsplit("/", 1)[-1]


def parse_bybit(payload: dict) -> list[dict]:
    if payload.get("retCode") != 0:
        raise ValueError(f"bybit error {payload.get('retCode')}")
    rows = []
    for item in payload["result"]["list"] or []:
        # Old items lack one or both times. The gap stays empty so the study can leave them out.
        a, b = optional_ms(item.get("publishTime")), optional_ms(item["dateTimestamp"])
        rows.append(dict(
            source="bybit", id=slug(item["url"]), url=item["url"], kind=(item.get("type") or {}).get("key") or "unknown",
            tags=json.dumps(item.get("tags") or []), title=item["title"],
            description=item.get("description") or "", time_a=a, time_b=b, published=max(a or 0, b or 0) or None,
            effective_start=effective_ms(item.get("startDateTimestamp")),
            effective_end=effective_ms(item.get("endDateTimestamp"))))
    return rows


def parse_okx(payload: dict) -> tuple[list[dict], int]:
    if payload.get("code") != "0":
        raise ValueError(f"okx error {payload.get('code')}")
    block = payload["data"][0]
    rows = []
    for item in block["details"]:
        a = check_ms(item["pTime"])
        b = check_ms(item.get("businessPTime") or a)
        rows.append(dict(
            source="okx", id=slug(item["url"]), url=item["url"], kind=item["annType"], tags="[]",
            title=item["title"], description="", time_a=a, time_b=b, published=max(a, b),
            effective_start=None, effective_end=None))
    return rows, int(block["totalPage"])


def connect(path: Path | str = DATA / "store.duckdb") -> duckdb.DuckDBPyConnection:
    if path != ":memory:":
        Path(path).parent.mkdir(parents=True, exist_ok=True)
    db = duckdb.connect(str(path))
    db.execute(SCHEMA)
    return db


def save(db, rows: list[dict], received: int, backfill: bool) -> list[dict]:
    """Insert versions not seen before and return them. Old rows are never changed."""
    fresh = []
    for row in rows:
        row = dict(row, sha256=digest(row["title"], row["description"]),
                   first_receipt=received, backfill=backfill)
        known = db.execute("select 1 from versions where source=? and id=? and sha256=?",
                           [row["source"], row["id"], row["sha256"]]).fetchone()
        if known is None:
            names = ", ".join(row)
            marks = ", ".join("?" * len(row))
            db.execute(f"insert into versions ({names}) values ({marks})", list(row.values()))
            fresh.append(row)
    return fresh


def now_ms() -> int:
    return time.time_ns() // 1_000_000


def main(first_page: int = 1) -> None:
    db = connect()
    page, total = first_page - 1, 0
    while True:
        page += 1
        payload = json.loads(fetch(BYBIT.format(page)))
        rows = parse_bybit(payload)
        if not rows:
            break
        total += len(save(db, rows, now_ms(), True))
        if page % 50 == 0:
            print("bybit page", page, "new", total, flush=True)
        time.sleep(0.15)
    page, last, total = 1, 1, 0
    while page <= last:
        rows, last = parse_okx(json.loads(fetch(OKX.format(page))))
        total += len(save(db, rows, now_ms(), True))
        if page % 50 == 0:
            print("okx page", page, "of", last, "new", total, flush=True)
        page += 1
        time.sleep(0.5)
    print(db.execute("select source, count(*), count(distinct id) from versions group by 1").fetchall())


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 1)
