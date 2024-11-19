from __future__ import annotations

import hashlib
import http.client
import io
import threading
import time
import zipfile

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
