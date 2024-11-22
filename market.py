from __future__ import annotations

import hashlib
import http.client
import io
import threading
import time
import zipfile

import numpy as np
import polars as pl

from store import AGENT

HOST = "data.binance.vision"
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
