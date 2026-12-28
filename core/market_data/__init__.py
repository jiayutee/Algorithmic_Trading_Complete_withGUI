"""Unified market data layer (board T11, slice S1). Proposal: docs/proposals/unified_market_data.md.

One entry point for bars and quotes across asset classes, with an ordered fallback chain per asset kind and a circuit
breaker per provider, so one failing source (rate limit, outage, stale feed) never blanks a chart.

    from core.market_data import default_market_data
    md = default_market_data()
    res = md.get_bars("BTCUSDT", "45m", days=10)   # custom intervals are resampled from a native one
    res.df, res.source, res.delayed, res.attempts
    q = md.get_quote("AAPL")                       # QuoteResult: q.quote.price, q.quote.age_s, q.source

All times are UTC. `core.market_data.hub` streams bars and quotes over a local websocket; the Dash "Live Chart (beta)" tab
(dash_app/live_chart.py) is its first screen. `core.market_data.sessions` knows when each kind of market is open.
"""
from core.market_data.models import Bar, BarsResult, Quote, QuoteResult
from core.market_data.aggregator import BarAggregator, parse_interval, pick_base, resample_bars
from core.market_data.provider import MarketDataProvider
from core.market_data.registry import MarketData, default_market_data

__all__ = ["Bar", "BarsResult", "Quote", "QuoteResult", "BarAggregator", "parse_interval", "pick_base", "resample_bars",
           "MarketDataProvider", "MarketData", "default_market_data"]
