from __future__ import annotations

import tempfile
from pathlib import Path

import duckdb

from market import checked


def by_sql(symbol: str, minute: int) -> float:
    """Mean log depth in the hour from `minute` minus the hour before, for one symbol."""
    from events import day_of
    days = sorted({day_of((minute + k) * 60_000) for k in (-60, 59)})
    with tempfile.TemporaryDirectory() as folder:
        for day in days:
            raw = checked(f"data/futures/um/daily/bookDepth/{symbol}/{symbol}-bookDepth-{day}.zip")
            Path(folder, f"{day}.csv").write_bytes(raw)
        query = f"""
          with snaps as (
            select timestamp::timestamp as t, sum(notional::double) as total
            from read_csv('{Path(folder).as_posix()}/*.csv', header=true, all_varchar=true)
            where abs(percentage::double) = 1 group by 1 having count(*) = 2),
          minutes as (
            select epoch(date_trunc('minute', t))::bigint // 60 as m, ln(avg(total)) as v from snaps group by 1)
          select avg(v) filter (m >= {minute} and m < {minute + 60})
               - avg(v) filter (m >= {minute - 60} and m < {minute}) from minutes"""
        return duckdb.sql(query).fetchall()[0][0]
