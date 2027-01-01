"""Yahoo Finance chart API (public, no key, no crumb): every asset kind, the free fallback of last resort.

Bars use the existing ``core.yahoo_chart.fetch_chart`` (adjusted) with ``utc=True``: the rest of the app still
uses exchange-local times, but everything in core/market_data is UTC, so stock and FX candles line up with quotes.
Quotes read the chart endpoint's ``meta.regularMarketPrice`` and ``regularMarketTime`` (UTC epoch seconds).
Futures on Yahoo are delayed (typically 10-30 min), so they are flagged ``delayed``.
"""
from __future__ import annotations

from typing import Optional

import pandas as pd
import requests

from core.market_data.models import Quote
from core.market_data.provider import MarketDataProvider
from core.yahoo_chart import fetch_chart

_URL = "https://query1.finance.yahoo.com/v8/finance/chart/{symbol}"
_HEADERS = {"User-Agent": "Mozilla/5.0"}
# Our interval names -> Yahoo's. Yahoo has no 4h/3m etc.; those are resampled from the largest native divisor.
_TO_YAHOO = {"1m": "1m", "2m": "2m", "5m": "5m", "15m": "15m", "30m": "30m", "1h": "60m", "90m": "90m",
             "1d": "1d", "1w": "1wk"}
# Yahoo's own history limits for intraday intervals (days); longer requests are clipped instead of failing.
_MAX_DAYS = {"1m": 7, "2m": 59, "5m": 59, "15m": 59, "30m": 59, "90m": 59, "1h": 729}


def yahoo_symbol(symbol: str) -> str:
    """BTCUSDT -> BTC-USD; everything else unchanged (AAPL, ^GSPC, EURUSD=X, GC=F)."""
    s = str(symbol or "").upper()
    return s[:-4] + "-USD" if s.endswith("USDT") and len(s) > 4 else s


class YahooProvider(MarketDataProvider):
    name = "yahoo"
    kinds = frozenset({"crypto", "stock", "etf", "index", "future", "fx"})
    native_intervals = frozenset(_TO_YAHOO)
    index_tz = "UTC"
    delayed_kinds = frozenset({"future"})

    def __init__(self, session: Optional[requests.Session] = None, timeout: float = 10.0, fetch=fetch_chart):
        self._session, self._timeout, self._fetch = session, timeout, fetch

    def get_bars(self, symbol: str, interval: str, days: float) -> pd.DataFrame:
        days = min(float(days), _MAX_DAYS.get(interval, days))
        return self._fetch(yahoo_symbol(symbol), days=max(1, int(round(days))), interval=_TO_YAHOO[interval],
                           timeout=self._timeout, retries=1, session=self._session, utc=True)

    def get_quote(self, symbol: str) -> Optional[Quote]:
        getter = (self._session or requests).get
        r = getter(_URL.format(symbol=yahoo_symbol(symbol)), params={"range": "1d", "interval": "1m"},
                   headers=_HEADERS, timeout=self._timeout)
        if r.status_code != 200:
            raise RuntimeError(f"HTTP {r.status_code}")
        meta = r.json()["chart"]["result"][0]["meta"]
        price, ts = meta.get("regularMarketPrice"), meta.get("regularMarketTime")
        if price is None or ts is None:
            return None
        from core.instruments import kind_of
        return Quote(symbol=symbol, price=float(price), ts_ms=int(ts) * 1000, source=self.name,
                     delayed=self.is_delayed(kind_of(symbol)))
