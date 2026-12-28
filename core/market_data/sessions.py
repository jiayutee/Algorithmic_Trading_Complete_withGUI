"""Is the market for an instrument open at a given moment? Board T11 slice S2b, improvement 1 of the unified plan.

A two-hour-old AAPL price after the close is correct, not stale: the chart must say "Market closed" instead of "Live".

Rules (all computed, no calendar download):
  crypto             always open.
  stock, etf, index  NYSE regular session, 09:30-16:00 New York (13:00 on early-close days), NYSE full-day holidays.
  fx                 Sunday 17:00 to Friday 17:00 New York (22:00 UTC in winter, 21:00 UTC in summer).
  future             CME Globex: Sunday 18:00 to Friday 17:00 New York with a daily 17:00-18:00 break; closed for the
                     New Year, Good Friday and Christmas sessions.
Not modelled: unscheduled closures (storms, days of mourning), shortened futures sessions on other US holidays, products
with their own hours (e.g. grains), pre-market and after-hours trading.
"""
from __future__ import annotations

from datetime import date, datetime, time as dtime, timedelta, timezone
from functools import lru_cache
from typing import FrozenSet, Optional
from zoneinfo import ZoneInfo

NEW_YORK = ZoneInfo("America/New_York")


def _easter(year: int) -> date:
    """Gregorian Easter Sunday (anonymous / Meeus algorithm)."""
    a, b, c = year % 19, year // 100, year % 100
    d, e = divmod(b, 4)
    g = (8 * b + 13) // 25
    h = (19 * a + b - d - g + 15) % 30
    i, k = divmod(c, 4)
    m = (32 + 2 * e + 2 * i - h - k) % 7
    n = (a + 11 * h + 22 * m) // 451
    month, day = divmod(h + m - 7 * n + 114, 31)
    return date(year, month, day + 1)


def _nth_monday(year: int, month: int, n: int) -> date:
    first = date(year, month, 1)
    return first + timedelta(days=(0 - first.weekday()) % 7 + 7 * (n - 1))


def _thanksgiving(year: int) -> date:
    first = date(year, 11, 1)
    return first + timedelta(days=(3 - first.weekday()) % 7 + 21)


def _observed(d: date) -> date:
    """Saturday holidays are observed on Friday, Sunday holidays on Monday."""
    return d + timedelta(days={5: -1, 6: 1}.get(d.weekday(), 0))


@lru_cache(maxsize=64)
def nyse_holidays(year: int) -> FrozenSet[date]:
    """Full-day NYSE holidays observed in ``year`` (rules in force since 2022, when Juneteenth was added)."""
    new_year = date(year, 1, 1)
    days = {
        _nth_monday(year, 1, 3), _nth_monday(year, 2, 3),                       # Martin Luther King Jr., Presidents' Day
        _easter(year) - timedelta(days=2),                                      # Good Friday
        date(year, 5, 31) - timedelta(days=date(year, 5, 31).weekday()),        # Memorial Day (last Monday of May)
        _observed(date(year, 6, 19)), _observed(date(year, 7, 4)),
        _nth_monday(year, 9, 1), _thanksgiving(year), _observed(date(year, 12, 25)),
    }
    if new_year.weekday() != 5:                 # NYSE rule: a Saturday New Year's Day is not moved to the old year
        days.add(_observed(new_year))
    return frozenset(days)


def is_early_close(d: date) -> bool:
    """13:00 New York close: 3 July, the day after Thanksgiving and 24 December, when those are trading days."""
    return ((d.month, d.day) in ((7, 3), (12, 24)) or d == _thanksgiving(d.year) + timedelta(days=1)) \
        and d.weekday() < 5 and d not in nyse_holidays(d.year)


def _future_full_holiday(d: date) -> bool:
    return d in (_easter(d.year) - timedelta(days=2), _observed(date(d.year, 12, 25))) or \
        (d == _observed(date(d.year, 1, 1)))


def market_open(kind: str, ts: float) -> Optional[bool]:
    """True/False for a known instrument kind at UTC epoch seconds ``ts``; None for an unknown kind."""
    if kind == "crypto":
        return True
    ny = datetime.fromtimestamp(ts, tz=timezone.utc).astimezone(NEW_YORK)
    if kind in ("stock", "etf", "index"):
        d = ny.date()
        if d.weekday() >= 5 or d in nyse_holidays(d.year):
            return False
        return dtime(9, 30) <= ny.time() < (dtime(13, 0) if is_early_close(d) else dtime(16, 0))
    wall = ny.replace(tzinfo=None)              # wall-clock arithmetic, so the session edge stays put across DST changes
    if kind == "fx":
        return (wall + timedelta(hours=7)).weekday() < 5            # 17:00 starts the next trading date
    if kind == "future":
        trade_date = (wall + timedelta(hours=6)).date()             # 18:00 starts the next trading date
        return wall.hour != 17 and trade_date.weekday() < 5 and not _future_full_holiday(trade_date)
    return None
