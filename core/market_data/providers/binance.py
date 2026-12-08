"""Binance spot (public, no key): bars through the existing SQLite kline cache, quotes from the ticker endpoint."""
from __future__ import annotations

import time
from typing import Optional

import pandas as pd
import requests

from core.kline_cache import BINANCE_INTERVALS, get_klines
from core.market_data.aggregator import parse_interval
from core.market_data.models import Quote
from core.market_data.provider import MarketDataProvider

_TICKER = "https://api.binance.com/api/v3/ticker/price"


class BinanceProvider(MarketDataProvider):
    name = "binance"
    kinds = frozenset({"crypto"})
    native_intervals = frozenset(BINANCE_INTERVALS)
    index_tz = "UTC"

    def __init__(self, session: Optional[requests.Session] = None, timeout: float = 8.0, klines=get_klines,
                 clock=time.time):
        self._session, self._timeout, self._klines, self._clock = session, timeout, klines, clock

    def get_bars(self, symbol: str, interval: str, days: float) -> pd.DataFrame:
        now_ms = int(self._clock() * 1000)
        step = parse_interval(interval) * 1000
        return self._klines(symbol.upper(), interval, now_ms - int(days * 86_400_000), now_ms + step)

    def get_quote(self, symbol: str) -> Optional[Quote]:
        getter = (self._session or requests).get
        r = getter(_TICKER, params={"symbol": symbol.upper()}, timeout=self._timeout)
        if r.status_code != 200:
            raise RuntimeError(f"HTTP {r.status_code}")
        price = float(r.json()["price"])
        # The ticker endpoint carries no timestamp; it is the live last trade price at request time.
        return Quote(symbol=symbol.upper(), price=price, ts_ms=int(self._clock() * 1000), source=self.name)
