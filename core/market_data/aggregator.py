"""Interval maths: parse any interval (incl. custom ones like 2m, 45m, 3h, 2d), resample bars, and build bars from trades.

Buckets are aligned to the UTC epoch (weeks to Monday 1970-01-05), the same way exchanges align candles, so a 4h bar built
here matches Binance's 4h bar. One implementation for every source, so chart, live bar and backtest use the same buckets.
"""
from __future__ import annotations

import re
from typing import Iterable, Optional, Tuple

import pandas as pd

from core.market_data.models import OHLCV, Bar, empty_frame

_UNITS = {"m": 60, "min": 60, "h": 3600, "d": 86400, "w": 604800, "wk": 604800}
_RE = re.compile(r"^\s*(\d+)\s*(m|min|h|d|wk|w)\s*$", re.IGNORECASE)
_WEEK_ORIGIN_MS = 4 * 86_400_000          # 1970-01-05 00:00 UTC, a Monday


def parse_interval(interval: str) -> int:
    """Seconds in ``interval``. Accepts 1m 45m 1h 3h 1d 2d 1w 1wk (case-insensitive). Months are not fixed-length: refused."""
    m = _RE.match(str(interval or ""))
    if not m or int(m.group(1)) <= 0:
        raise ValueError(f"unsupported interval {interval!r} (use e.g. 1m, 45m, 3h, 1d, 1w)")
    return int(m.group(1)) * _UNITS[m.group(2).lower()]


def bucket_start_ms(t_ms: int, period_s: int) -> int:
    step = period_s * 1000
    origin = _WEEK_ORIGIN_MS if period_s % 604800 == 0 else 0
    return ((int(t_ms) - origin) // step) * step + origin


def pick_base(interval: str, native: Iterable[str]) -> Optional[str]:
    """The native interval to fetch for ``interval``: itself if native, else the coarsest native interval that divides it
    (and whose buckets nest inside it). None if no native interval can build it."""
    target = parse_interval(interval)
    native = list(native)
    if interval in native:
        return interval
    best: Optional[Tuple[int, str]] = None
    for n in native:
        try:
            s = parse_interval(n)
        except ValueError:
            continue
        if s <= target and target % s == 0 and (s % 604800 != 0 or target % 604800 == 0):
            if best is None or s > best[0]:
                best = (s, n)
    return best[1] if best else None


def resample_bars(df: pd.DataFrame, interval: str) -> pd.DataFrame:
    """OHLCV bars -> coarser ``interval`` bars (first open, max high, min low, last close, summed volume).
    The index is treated as bar open times; it keeps whatever timezone convention it came with."""
    if df is None or df.empty:
        return empty_frame()
    period = parse_interval(interval)
    idx = pd.DatetimeIndex(df.index)
    tz = idx.tz
    naive = idx.tz_convert("UTC").tz_localize(None) if tz is not None else idx
    t_ms = ((naive - pd.Timestamp(0)) // pd.Timedelta(milliseconds=1)).tolist()   # resolution-independent (pandas 2/3)
    keys = [bucket_start_ms(t, period) for t in t_ms]
    work = df[[c for c in OHLCV if c in df.columns]].copy()
    if "Volume" not in work.columns:
        work["Volume"] = 0.0
    work["_k"] = keys
    out = work.groupby("_k", sort=True).agg(Open=("Open", "first"), High=("High", "max"), Low=("Low", "min"),
                                             Close=("Close", "last"), Volume=("Volume", "sum"))
    new_idx = pd.to_datetime(out.index.astype("int64"), unit="ms")
    if tz is not None:
        new_idx = new_idx.tz_localize("UTC").tz_convert(tz)
    out.index = pd.DatetimeIndex(new_idx, name="Datetime")
    return out[OHLCV].astype(float)


class BarAggregator:
    """Builds live bars from trades. ``on_trade`` returns (forming bar, bar that just closed or None).

    Trades older than the forming bar are ignored (counted in ``late_trades``): a closed bar is final, the same rule
    the kline cache uses, so a live chart never rewrites history.
    """

    def __init__(self, interval: str):
        self.interval = interval
        self.period_s = parse_interval(interval)
        self.current: Optional[Bar] = None
        self.late_trades = 0

    def seed(self, bar: Bar) -> None:
        """Continue from the last (possibly forming) bar of loaded history."""
        self.current = Bar(bar.t_ms, bar.open, bar.high, bar.low, bar.close, bar.volume)

    def on_trade(self, t_ms: int, price: float, qty: float = 0.0) -> Tuple[Optional[Bar], Optional[Bar]]:
        price, qty = float(price), float(qty or 0.0)
        if not price == price or price <= 0:          # NaN or non-positive: a bad tick, never a price
            return self.current, None
        start = bucket_start_ms(t_ms, self.period_s)
        cur = self.current
        if cur is None or start > cur.t_ms:
            closed = cur
            self.current = Bar(start, price, price, price, price, qty)
            return self.current, closed
        if start < cur.t_ms:
            self.late_trades += 1
            return cur, None
        cur.high = max(cur.high, price)
        cur.low = min(cur.low, price)
        cur.close = price
        cur.volume += qty
        return cur, None
