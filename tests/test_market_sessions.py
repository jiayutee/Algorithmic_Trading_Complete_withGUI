"""core/market_data/sessions.py: market hours. Expected dates are the published NYSE calendar, not our own arithmetic."""
from datetime import date, datetime, timezone

import pytest

from core.market_data.sessions import is_early_close, market_open, nyse_holidays


def ts(s):
    return datetime.fromisoformat(s).replace(tzinfo=timezone.utc).timestamp()


def test_nyse_holidays_match_the_published_calendar():
    assert nyse_holidays(2026) == {date(2026, 1, 1), date(2026, 1, 19), date(2026, 2, 16), date(2026, 4, 3), date(2026, 5, 25),
                                   date(2026, 6, 19), date(2026, 7, 3), date(2026, 9, 7), date(2026, 11, 26), date(2026, 12, 25)}
    assert nyse_holidays(2027) == {date(2027, 1, 1), date(2027, 1, 18), date(2027, 2, 15), date(2027, 3, 26), date(2027, 5, 31),
                                   date(2027, 6, 18), date(2027, 7, 5), date(2027, 9, 6), date(2027, 11, 25), date(2027, 12, 24)}
    assert date(2027, 12, 31) not in nyse_holidays(2027) and len(nyse_holidays(2028)) == 9   # Saturday New Year 2028 is not moved


def test_early_closes():
    assert is_early_close(date(2026, 11, 27)) and is_early_close(date(2026, 12, 24)) and is_early_close(date(2025, 7, 3))
    assert not is_early_close(date(2026, 7, 3)) and not is_early_close(date(2027, 12, 24))    # full holidays those years


@pytest.mark.parametrize("kind, when, expected", [
    ("crypto", "2026-12-25 12:00", True),
    ("stock", "2026-12-28 14:29", False), ("stock", "2026-12-28 14:30", True),       # winter: 09:30 = 14:30 UTC
    ("stock", "2026-12-28 20:59", True), ("etf", "2026-12-28 21:00", False),
    ("stock", "2026-07-01 13:30", True), ("index", "2026-07-01 20:00", False),       # summer: 09:30 = 13:30 UTC
    ("stock", "2026-12-26 15:00", False), ("stock", "2026-12-25 15:00", False),      # Saturday, Christmas
    ("stock", "2026-12-24 17:59", True), ("stock", "2026-12-24 18:00", False),       # 13:00 early close
    ("fx", "2026-12-27 21:59", False), ("fx", "2026-12-27 22:00", True),             # Sunday open, winter
    ("fx", "2026-07-05 21:00", True), ("fx", "2026-07-03 21:00", False),             # summer: 17:00 = 21:00 UTC
    ("fx", "2027-01-01 21:59", True), ("fx", "2027-01-01 22:00", False),
    ("future", "2026-12-27 22:59", False), ("future", "2026-12-27 23:00", True),     # Sunday 18:00
    ("future", "2026-12-28 22:30", False), ("future", "2026-12-28 23:00", True),     # daily break
    ("future", "2026-12-25 15:00", False), ("future", "2026-04-03 15:00", False),    # Christmas, Good Friday
    ("future", "2026-12-26 15:00", False),
    ("mystery", "2026-12-28 15:00", None),
])
def test_market_open(kind, when, expected):
    assert market_open(kind, ts(when)) is expected
