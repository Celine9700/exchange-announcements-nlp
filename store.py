from __future__ import annotations

import json


def check_ms(value) -> int:
    """Return an epoch in milliseconds, or fail if the unit is clearly something else."""
    value = int(value)
    if not 1_500_000_000_000 <= value <= 2_000_000_000_000:
        raise ValueError(f"not epoch milliseconds: {value}")
    return value


def optional_ms(value) -> int | None:
    return check_ms(value) if value not in (None, "", 0, "0") else None


def effective_ms(value) -> int | None:
    """Like optional_ms, but a mistyped date becomes missing."""
    try:
        return optional_ms(value)
    except ValueError:
        return None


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
