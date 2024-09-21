from __future__ import annotations

import datetime as dt
import re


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
