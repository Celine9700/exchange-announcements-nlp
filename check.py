"""Recompute depth outcomes for a few events straight from the raw files with SQL.

This shares no code with the study except the list of events, so an error in the minute
arrays, the time windows or the units would show up as a difference.

    python check.py dev 6
"""
from __future__ import annotations

import io
import random
import sys
import tempfile
from pathlib import Path

import duckdb

import features as ft
import study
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


def main() -> None:
    period, count = sys.argv[1], int(sys.argv[2])
    rows = [r for r in study.load_rows(period) if r["lag"] == 0]
    worst = 0.0
    for r in random.Random(4).sample(rows, count):
        got = ft.inputs(r["symbol"], r["at"], 60)
        if got is None:
            continue
        study_value = ft.outcomes(r["symbol"], got[1])[0]
        d = got[1]["d"]
        coin, btc, eth = (by_sql(s, d) for s in (r["symbol"], *ft.MARKET_COINS))
        other = coin - (btc + eth) / 2
        worst = max(worst, abs(other - study_value))
        print(f"{r['symbol']:>14} study {study_value:+.6f}  sql {other:+.6f}")
    print(f"largest difference {worst:.2e}")
    assert worst < 1e-5


if __name__ == "__main__":
    main()
