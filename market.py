"""Download Binance depth and one-minute candles for the days we need, one small array per coin-day.

Each saved array has 1,440 rows (UTC minutes) and these columns:
  0 mean USD resting within 1% of mid, both sides    1 share of that on the bid side
  2 number of depth snapshots                        3 open  4 high  5 low  6 close
  7 traded USD volume
Missing minutes are NaN (or 0 for the snapshot count).
"""
from __future__ import annotations

import hashlib
import http.client
import io
import threading
import time
import zipfile
from pathlib import Path

import numpy as np
import polars as pl

from store import AGENT, DATA

HOST = "data.binance.vision"
FOLDER = DATA / "minutes"
_local = threading.local()


def get(key: str) -> bytes | None:
    """Fetch one archive file over a kept-open connection. None means it does not exist."""
    for attempt in range(6):
        try:
            if getattr(_local, "link", None) is None:
                _local.link = http.client.HTTPSConnection(HOST, timeout=60)
            _local.link.request("GET", "/" + key, headers={"User-Agent": AGENT})
            reply = _local.link.getresponse()
            body = reply.read()
            if reply.status == 200:
                return body
            if reply.status == 404:
                return None
        except (http.client.HTTPException, OSError):
            pass
        _local.link = None
        time.sleep(1.5 * 2**attempt)
    raise RuntimeError(f"could not fetch {key}")


def checked(key: str) -> bytes | None:
    """The single CSV inside a zip whose SHA-256 matches the published checksum."""
    body = get(key)
    if body is None:
        return None
    listed = get(key + ".CHECKSUM")
    if listed is None or listed.decode().split()[0] != hashlib.sha256(body).hexdigest():
        raise ValueError(f"checksum mismatch for {key}")
    with zipfile.ZipFile(io.BytesIO(body)) as archive:
        return archive.read(archive.namelist()[0])


def depth_minutes(csv: bytes, day: str) -> np.ndarray:
    """Per-minute mean depth within 1%, bid share and snapshot count."""
    out = np.full((1440, 3), np.nan, np.float32)
    out[:, 2] = 0
    table = (pl.read_csv(io.BytesIO(csv), dtypes={"percentage": pl.Float64, "notional": pl.Float64})
             .filter(pl.col("percentage").abs() == 1.0)
             .with_columns(pl.col("timestamp").str.to_datetime("%Y-%m-%d %H:%M:%S"))
             .filter(pl.col("timestamp").dt.strftime("%Y-%m-%d") == day)
             .group_by("timestamp")
             .agg(bid=pl.col("notional").filter(pl.col("percentage") < 0).sum(),
                  ask=pl.col("notional").filter(pl.col("percentage") > 0).sum(), sides=pl.len())
             .filter((pl.col("sides") == 2) & (pl.col("bid") > 0) & (pl.col("ask") > 0))
             .with_columns(minute=pl.col("timestamp").dt.hour().cast(pl.Int32) * 60 + pl.col("timestamp").dt.minute(),
                           total=pl.col("bid") + pl.col("ask"))
             .group_by("minute").agg(pl.col("total").mean(), (pl.col("bid") / pl.col("total")).mean().alias("share"),
                                     pl.len().alias("n")))
    if table.height:
        rows = table["minute"].to_numpy()
        out[rows] = table.select("total", "share", "n").to_numpy()
    return out


def candle_minutes(csv: bytes, day: str) -> np.ndarray:
    out = np.full((1440, 5), np.nan, np.float32)
    header = not csv[:1].isdigit()
    table = pl.read_csv(io.BytesIO(csv), has_header=header, infer_schema_length=0)
    table = table.select(
        pl.col(table.columns[0]).cast(pl.Int64), *[pl.col(table.columns[i]).cast(pl.Float64) for i in (1, 2, 3, 4, 7)]).to_numpy()
    stamp = table[:, 0].copy()
    if stamp[0] > 1e14:  # microseconds
        stamp /= 1000
    start = np.datetime64(day, "ms").astype(np.int64)
    minute = ((stamp - start) // 60_000).astype(int)
    good = (minute >= 0) & (minute < 1440)
    out[minute[good]] = table[good, 1:]
    return out


def path_for(symbol: str, day: str) -> Path:
    return FOLDER / symbol / f"{day}.npy"


def download(job: tuple[str, str]) -> str:
    symbol, day = job
    target = path_for(symbol, day)
    if target.exists():
        return "kept"
    depth = checked(f"data/futures/um/daily/bookDepth/{symbol}/{symbol}-bookDepth-{day}.zip")
    candles = checked(f"data/futures/um/daily/klines/{symbol}/1m/{symbol}-1m-{day}.zip")
    if depth is None or candles is None:
        return "missing"
    target.parent.mkdir(parents=True, exist_ok=True)
    part = target.with_suffix(".part.npy")
    np.save(part, np.hstack([depth_minutes(depth, day), candle_minutes(candles, day)]))
    part.replace(target)
    return "new"
