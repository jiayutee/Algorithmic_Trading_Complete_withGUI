"""Fallback chains per asset kind, with a circuit breaker per provider (the news pipeline's SourceHealthRegistry).

For each request the chain is walked in order. A provider is skipped while its circuit is open; an exception, an empty
frame or a stale quote moves on to the next one. Every step is recorded in ``attempts`` so the UI can say "Fallback: yahoo
(binance: error:Timeout)". Nothing here raises for data problems: if every provider fails the result is empty, not an error.
"""
from __future__ import annotations

import threading
import time
from typing import Callable, Dict, List, Optional, Sequence

from core.logger import logger
from core.market_data.aggregator import parse_interval, pick_base, resample_bars
from core.market_data.models import BarsResult, QuoteResult, empty_frame
from core.market_data.provider import MarketDataProvider
from core.news_health import SourceHealthRegistry

# A quote older than this (seconds) is "stale" and the next provider is tried. None = never stale (markets close; a
# Friday close is still the right stock price on Sunday). Crypto trades 24/7, so an old crypto price means a dead feed.
DEFAULT_QUOTE_MAX_AGE: Dict[str, Optional[float]] = {"crypto": 60.0}


def _classify(exc: BaseException) -> str:
    name = type(exc).__name__
    return "timeout" if "timeout" in name.lower() else "error"


class MarketData:
    def __init__(self, chains: Dict[str, Sequence[MarketDataProvider]], *, health: Optional[SourceHealthRegistry] = None,
                 kind_of: Optional[Callable[[str], str]] = None,
                 quote_max_age: Optional[Dict[str, Optional[float]]] = None,
                 clock: Callable[[], float] = time.time):
        self.chains = {k: list(v) for k, v in chains.items()}
        self.health = health or SourceHealthRegistry(threshold=2, base_cooldown=60.0, max_cooldown=900.0)
        if kind_of is None:
            from core.instruments import kind_of as kind_of
        self.kind_of = kind_of
        self.quote_max_age = dict(DEFAULT_QUOTE_MAX_AGE if quote_max_age is None else quote_max_age)
        self._clock = clock

    def providers_for(self, symbol: str) -> List[MarketDataProvider]:
        return list(self.chains.get(self.kind_of(symbol), []))

    # ------------------------------------------------------------------ bars
    def get_bars(self, symbol: str, interval: str = "1d", days: float = 365) -> BarsResult:
        parse_interval(interval)                                  # bad interval is a caller bug: raise ValueError early
        kind = self.kind_of(symbol)
        res = BarsResult(symbol=symbol, interval=interval, df=empty_frame())
        for p in self.chains.get(kind, []):
            base = pick_base(interval, p.native_intervals)
            if base is None:
                res.attempts.append((p.name, "unsupported"))
                continue
            if not self.health.allow(p.name):
                res.attempts.append((p.name, "skipped"))
                continue
            t0 = time.monotonic()
            try:
                df = p.get_bars(symbol, base, days)
            except Exception as exc:  # noqa: BLE001 -- any provider failure means "try the next one"
                self.health.record(p.name, 0, time.monotonic() - t0, error=type(exc).__name__, failure_class=_classify(exc))
                res.attempts.append((p.name, f"error:{type(exc).__name__}"))
                logger.warning("market data: %s bars %s %s failed: %s", p.name, symbol, base, type(exc).__name__)
                continue
            n = 0 if df is None else len(df)
            # An empty answer can mean "unknown symbol", not a broken source: it does not open the circuit.
            self.health.record(p.name, n, time.monotonic() - t0, failure_class="ok" if n else "ok_empty")
            if not n:
                res.attempts.append((p.name, "empty"))
                continue
            res.attempts.append((p.name, "ok"))
            res.df = df if base == interval else resample_bars(df, interval)
            res.source, res.native_interval = p.name, base
            res.delayed, res.index_tz = p.is_delayed(kind), p.index_tz
            return res
        logger.warning("market data: no provider had %s %s bars (%s)", symbol, interval, res.attempts)
        return res

    # ------------------------------------------------------------------ quotes
    def get_quote(self, symbol: str) -> QuoteResult:
        kind = self.kind_of(symbol)
        max_age = self.quote_max_age.get(kind)
        res = QuoteResult(symbol=symbol)
        best_stale = None
        for p in self.chains.get(kind, []):
            if not self.health.allow(p.name):
                res.attempts.append((p.name, "skipped"))
                continue
            t0 = time.monotonic()
            try:
                q = p.get_quote(symbol)
            except Exception as exc:  # noqa: BLE001
                self.health.record(p.name, 0, time.monotonic() - t0, error=type(exc).__name__, failure_class=_classify(exc))
                res.attempts.append((p.name, f"error:{type(exc).__name__}"))
                continue
            if q is None or not (q.price == q.price) or q.price <= 0:
                self.health.record(p.name, 0, time.monotonic() - t0, failure_class="ok_empty")
                res.attempts.append((p.name, "empty"))
                continue
            # A stale feed is a failing feed for 24/7 markets: count it so a frozen source is skipped for a while.
            if max_age is not None and q.age_s(self._clock()) > max_age:
                self.health.record(p.name, 0, time.monotonic() - t0, error="stale", failure_class="error")
                res.attempts.append((p.name, "stale"))
                if best_stale is None or q.ts_ms > best_stale.ts_ms:
                    best_stale = q
                continue
            self.health.record(p.name, 1, time.monotonic() - t0, failure_class="ok")
            res.attempts.append((p.name, "ok"))
            res.quote = q
            return res
        if best_stale is not None:
            res.quote, res.stale = best_stale, True
        return res

    # ------------------------------------------------------------------ status
    def status(self) -> List[dict]:
        seen, rows = set(), []
        for kind, chain in self.chains.items():
            for i, p in enumerate(chain):
                rows.append({"kind": kind, "rank": i, "provider": p.name, "available": self.health.allow(p.name),
                             "retry_in_s": round(self.health.seconds_until_retry(p.name), 1)})
                seen.add(p.name)
        return rows


_DEFAULT: Optional[MarketData] = None
_DEFAULT_LOCK = threading.Lock()


def build_default_chains() -> Dict[str, List[MarketDataProvider]]:
    """Free sources only (owner decision 2026-12-08). Keyed sources (Alpaca, Finnhub, IBKR) join the chains in S3/S5."""
    from core.market_data.providers.binance import BinanceProvider, vision_provider
    from core.market_data.providers.yahoo import YahooProvider
    binance, vision, yahoo = BinanceProvider(), vision_provider(), YahooProvider()
    return {"crypto": [binance, vision, yahoo], "stock": [yahoo], "etf": [yahoo], "index": [yahoo], "future": [yahoo], "fx": [yahoo]}


def default_market_data() -> MarketData:
    """Process-wide instance, so provider health is shared by every caller (as with the news HEALTH registry)."""
    global _DEFAULT
    with _DEFAULT_LOCK:
        if _DEFAULT is None:
            _DEFAULT = MarketData(build_default_chains())
        return _DEFAULT
