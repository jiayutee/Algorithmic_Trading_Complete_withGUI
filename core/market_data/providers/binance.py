"""Binance spot (public, no key): bars through the existing SQLite kline cache, quotes from the ticker endpoint.

Two hosts serve the same public market data API: ``api.binance.com`` (primary) and ``data-api.binance.vision`` (Binance's
market-data-only mirror; reachable from some networks where api.binance.com answers HTTP 451, e.g. the cloud runners).
Both write the same cache rows, since the candles are identical."""
from __future__ import annotations

import time
from typing import Optional

import pandas as pd
import requests

from core import kline_cache
from core.kline_cache import BINANCE_INTERVALS, get_klines
from core.market_data.aggregator import parse_interval
from core.market_data.models import Quote
from core.market_data.provider import MarketDataProvider

MAIN_BASE = "https://api.binance.com"
VISION_BASE = "https://data-api.binance.vision"


class BinanceProvider(MarketDataProvider):
    name = "binance"
    kinds = frozenset({"crypto"})
    native_intervals = frozenset(BINANCE_INTERVALS)
    index_tz = "UTC"

    def __init__(self, session: Optional[requests.Session] = None, timeout: float = 8.0, klines=get_klines,
                 clock=time.time, base_url: str = MAIN_BASE, name: Optional[str] = None):
        self._session, self._timeout, self._klines, self._clock = session, timeout, klines, clock
        self.base_url = base_url.rstrip("/")
        if name:
            self.name = name

    def get_bars(self, symbol: str, interval: str, days: float) -> pd.DataFrame:
        now_ms = int(self._clock() * 1000)
        step = parse_interval(interval) * 1000
        kw = {}
        if self.base_url != MAIN_BASE:
            url = self.base_url + "/api/v3/klines"
            kw["fetch"] = lambda s, i, a, b: kline_cache.fetch_range_http(s, i, a, b, url=url)   # looked up per call (tests swap it)
        return self._klines(symbol.upper(), interval, now_ms - int(days * 86_400_000), now_ms + step, **kw)

    def get_quote(self, symbol: str) -> Optional[Quote]:
        getter = (self._session or requests).get
        r = getter(self.base_url + "/api/v3/ticker/price", params={"symbol": symbol.upper()}, timeout=self._timeout)
        if r.status_code != 200:
            raise RuntimeError(f"HTTP {r.status_code}")
        price = float(r.json()["price"])
        # The ticker endpoint carries no timestamp; it is the live last trade price at request time.
        return Quote(symbol=symbol.upper(), price=price, ts_ms=int(self._clock() * 1000), source=self.name)


def vision_provider(**kw) -> BinanceProvider:
    """Same API on Binance's market-data mirror host: the crypto fallback when api.binance.com is blocked (HTTP 451)."""
    return BinanceProvider(base_url=VISION_BASE, name="binance_vision", **kw)
