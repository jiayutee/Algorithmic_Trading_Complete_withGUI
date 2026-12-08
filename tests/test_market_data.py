"""core/market_data (T11 slice S1): interval maths, trade->bar aggregation, fallback chains, circuit breaker, providers.
Network-free: providers get fake fetchers/sessions."""
from __future__ import annotations

import pandas as pd
import pytest

from core.market_data import BarAggregator, MarketData, MarketDataProvider, Quote, parse_interval, pick_base, resample_bars
from core.market_data.aggregator import bucket_start_ms
from core.market_data.providers.binance import BinanceProvider
from core.market_data.providers.yahoo import YahooProvider, yahoo_symbol
from core.news_health import SourceHealthRegistry
from core.kline_cache import fetch_range_http as REAL_FETCH_RANGE   # bound before conftest swaps it out

NOW = 1_765_000_000.0          # fixed clock (2025-12-06), seconds


def frame(n=6, start="2026-01-05 00:00", freq="15min", price=100.0):
    idx = pd.date_range(start, periods=n, freq=freq, name="Datetime")
    return pd.DataFrame({"Open": [price + i for i in range(n)], "High": [price + i + 2 for i in range(n)],
                         "Low": [price + i - 1 for i in range(n)], "Close": [price + i + 1 for i in range(n)],
                         "Volume": [10.0] * n}, index=idx)


class Fake(MarketDataProvider):
    def __init__(self, name, kinds=("crypto",), native=("1m", "15m", "1h", "1d"), bars=None, quote=None, exc=None,
                 delayed=()):
        self.name, self.kinds, self.native_intervals = name, frozenset(kinds), frozenset(native)
        self.delayed_kinds = frozenset(delayed)
        self._bars, self._quote, self._exc, self.calls = bars, quote, exc, []

    def get_bars(self, symbol, interval, days):
        self.calls.append(("bars", symbol, interval, days))
        if self._exc:
            raise self._exc
        return self._bars if self._bars is not None else pd.DataFrame()

    def get_quote(self, symbol):
        self.calls.append(("quote", symbol))
        if self._exc:
            raise self._exc
        return self._quote


def md(chains, **kw):
    health = SourceHealthRegistry(threshold=2, base_cooldown=60.0, clock=lambda: 0.0)
    return MarketData(chains, health=health, clock=lambda: NOW, **kw)


# ---------------------------------------------------------------- interval maths
@pytest.mark.parametrize("s,sec", [("1m", 60), ("45m", 2700), ("3h", 10800), ("1d", 86400), ("2d", 172800),
                                   ("1w", 604800), ("1wk", 604800), ("15MIN", 900)])
def test_parse_interval(s, sec):
    assert parse_interval(s) == sec


@pytest.mark.parametrize("bad", ["", "1mo", "0m", "abc", None, "-5m"])
def test_parse_interval_rejects(bad):
    with pytest.raises(ValueError):
        parse_interval(bad)


def test_pick_base():
    native = {"1m", "5m", "15m", "1h", "1d", "1w"}
    assert pick_base("1h", native) == "1h"
    assert pick_base("45m", native) == "15m"
    assert pick_base("3h", native) == "1h"
    assert pick_base("2d", native) == "1d"
    assert pick_base("2w", native) == "1w"
    assert pick_base("7m", native) == "1m"
    assert pick_base("1m", {"5m"}) is None


def test_week_buckets_start_on_monday():
    wed = int(pd.Timestamp("2026-01-07 13:00").value // 10**6)       # a Wednesday
    assert pd.Timestamp(bucket_start_ms(wed, 604800), unit="ms").day_name() == "Monday"


def test_resample_45m_from_15m():
    out = resample_bars(frame(6), "45m")
    assert len(out) == 2
    first = out.iloc[0]
    assert (first.Open, first.High, first.Low, first.Close, first.Volume) == (100, 104, 99, 103, 30)
    assert out.index[1] == pd.Timestamp("2026-01-05 00:45")


def test_resample_keeps_timezone_and_empty():
    df = frame(4, freq="1h")
    df.index = df.index.tz_localize("UTC")
    out = resample_bars(df, "2h")
    assert str(out.index.tz) == "UTC" and len(out) == 2
    assert resample_bars(pd.DataFrame(), "1h").empty


# ---------------------------------------------------------------- aggregator
def test_aggregator_builds_and_closes_bars():
    agg = BarAggregator("1m")
    t0 = int(pd.Timestamp("2026-01-05 10:00:05").value // 10**6)
    cur, closed = agg.on_trade(t0, 100, 1)
    assert closed is None and cur.open == 100
    agg.on_trade(t0 + 10_000, 105, 2)
    cur, _ = agg.on_trade(t0 + 20_000, 98, 1)
    assert (cur.high, cur.low, cur.close, cur.volume) == (105, 98, 98, 4)
    cur, closed = agg.on_trade(t0 + 60_000, 99, 1)
    assert closed.close == 98 and cur.open == 99 and cur.t_ms == closed.t_ms + 60_000


def test_aggregator_ignores_late_and_bad_ticks():
    agg = BarAggregator("1m")
    t0 = int(pd.Timestamp("2026-01-05 10:01:00").value // 10**6)
    agg.on_trade(t0, 100)
    cur, closed = agg.on_trade(t0 - 30_000, 50)
    assert closed is None and cur.low == 100 and agg.late_trades == 1
    cur, _ = agg.on_trade(t0 + 1000, float("nan"))
    assert cur.close == 100
    cur, _ = agg.on_trade(t0 + 1000, 0)
    assert cur.close == 100


# ---------------------------------------------------------------- registry: bars
def test_primary_answers_no_fallback():
    a, b = Fake("a", bars=frame()), Fake("b", bars=frame(price=1))
    r = md({"crypto": [a, b]}, kind_of=lambda s: "crypto").get_bars("BTCUSDT", "15m", 1)
    assert r.ok and r.source == "a" and not r.fallback_used and b.calls == []


def test_falls_back_on_error_and_empty():
    a = Fake("a", exc=TimeoutError("x"))
    b = Fake("b", bars=pd.DataFrame())
    c = Fake("c", bars=frame())
    r = md({"crypto": [a, b, c]}, kind_of=lambda s: "crypto").get_bars("BTCUSDT", "15m", 1)
    assert r.source == "c" and r.fallback_used
    assert r.attempts == [("a", "error:TimeoutError"), ("b", "empty"), ("c", "ok")]


def test_all_fail_returns_empty_not_raise():
    r = md({"crypto": [Fake("a", exc=RuntimeError())]}, kind_of=lambda s: "crypto").get_bars("X", "1d", 5)
    assert not r.ok and r.source == "" and r.df.empty


def test_custom_interval_resampled_from_native():
    a = Fake("a", bars=frame(6))
    r = md({"crypto": [a]}, kind_of=lambda s: "crypto").get_bars("BTCUSDT", "45m", 1)
    assert a.calls[0][2] == "15m" and r.native_interval == "15m" and len(r.df) == 2


def test_unsupported_interval_skips_provider():
    a = Fake("a", native=("1d",))
    b = Fake("b", native=("1m",), bars=frame(3, freq="1min"))
    r = md({"crypto": [a, b]}, kind_of=lambda s: "crypto").get_bars("BTCUSDT", "3m", 1)
    assert r.attempts[0] == ("a", "unsupported") and r.source == "b" and a.calls == []


def test_bad_interval_raises():
    with pytest.raises(ValueError):
        md({}, kind_of=lambda s: "crypto").get_bars("X", "1mo")


def test_circuit_opens_after_two_failures_then_recovers():
    mono = [0.0]
    health = SourceHealthRegistry(threshold=2, base_cooldown=60.0, clock=lambda: mono[0])
    a, b = Fake("a", exc=RuntimeError()), Fake("b", bars=frame())
    m = MarketData({"crypto": [a, b]}, health=health, kind_of=lambda s: "crypto", clock=lambda: NOW)
    m.get_bars("X", "15m", 1)
    m.get_bars("X", "15m", 1)
    r = m.get_bars("X", "15m", 1)
    assert r.attempts[0] == ("a", "skipped") and len(a.calls) == 2
    assert any(row["provider"] == "a" and not row["available"] for row in m.status())
    mono[0] = 61.0
    a._exc, a._bars = None, frame()
    assert m.get_bars("X", "15m", 1).source == "a"           # trial after cool-down succeeds, circuit closes


def test_empty_answers_do_not_open_circuit():
    a, b = Fake("a", bars=pd.DataFrame()), Fake("b", bars=frame())
    m = md({"crypto": [a, b]}, kind_of=lambda s: "crypto")
    for _ in range(3):
        m.get_bars("X", "15m", 1)
    assert len(a.calls) == 3


def test_delayed_flag_and_tz_come_from_provider():
    y = Fake("y", kinds=("future",), bars=frame(), delayed=("future",))
    y.index_tz = "exchange-local"
    r = md({"future": [y]}, kind_of=lambda s: "future").get_bars("GC=F", "15m", 1)
    assert r.delayed and r.index_tz == "exchange-local"


def test_unknown_kind_has_no_providers():
    r = md({"crypto": [Fake("a", bars=frame())]}, kind_of=lambda s: "fx").get_bars("EURUSD=X", "1d", 5)
    assert not r.ok and r.attempts == []


# ---------------------------------------------------------------- registry: quotes
def q(price, age_s, src="a"):
    return Quote("BTCUSDT", price, int((NOW - age_s) * 1000), src)


def test_quote_fresh_primary():
    r = md({"crypto": [Fake("a", quote=q(100, 1))]}, kind_of=lambda s: "crypto").get_quote("BTCUSDT")
    assert r.ok and r.quote.price == 100 and not r.stale and r.source == "a"


def test_stale_crypto_quote_falls_back():
    a, b = Fake("a", quote=q(100, 600)), Fake("b", quote=q(101, 2, "b"))
    r = md({"crypto": [a, b]}, kind_of=lambda s: "crypto").get_quote("BTCUSDT")
    assert r.source == "b" and r.attempts[0] == ("a", "stale")


def test_all_stale_returns_freshest_marked_stale():
    a, b = Fake("a", quote=q(100, 600)), Fake("b", quote=q(101, 300, "b"))
    r = md({"crypto": [a, b]}, kind_of=lambda s: "crypto").get_quote("BTCUSDT")
    assert r.stale and r.quote.price == 101


def test_stock_quote_never_stale_by_default():
    a = Fake("a", kinds=("stock",), quote=Quote("AAPL", 200, int((NOW - 3 * 86400) * 1000), "a"))
    r = md({"stock": [a]}, kind_of=lambda s: "stock").get_quote("AAPL")
    assert r.ok and not r.stale


def test_bad_quote_values_fall_back():
    a, b = Fake("a", quote=q(float("nan"), 1)), Fake("b", quote=q(101, 1, "b"))
    r = md({"crypto": [a, b]}, kind_of=lambda s: "crypto").get_quote("BTCUSDT")
    assert r.source == "b" and r.attempts[0] == ("a", "empty")


# ---------------------------------------------------------------- providers (no network)
class Resp:
    def __init__(self, status, payload):
        self.status_code, self._p = status, payload

    def json(self):
        return self._p


class Session:
    def __init__(self, resp):
        self.resp, self.calls = resp, []

    def get(self, url, **kw):
        self.calls.append((url, kw))
        return self.resp


def test_binance_bars_use_kline_cache_window():
    seen = {}

    def klines(symbol, interval, start_ms, end_ms):
        seen.update(symbol=symbol, interval=interval, start=start_ms, end=end_ms)
        return frame(2)
    p = BinanceProvider(klines=klines, clock=lambda: NOW)
    assert len(p.get_bars("btcusdt", "1h", 2)) == 2
    assert seen["symbol"] == "BTCUSDT" and seen["end"] - seen["start"] == 2 * 86_400_000 + 3_600_000


def test_binance_quote_and_http_error():
    p = BinanceProvider(session=Session(Resp(200, {"price": "97000.5"})), clock=lambda: NOW)
    qt = p.get_quote("BTCUSDT")
    assert qt.price == 97000.5 and qt.source == "binance" and qt.age_s(NOW) == 0
    with pytest.raises(RuntimeError):
        BinanceProvider(session=Session(Resp(429, {}))).get_quote("BTCUSDT")


def test_yahoo_symbol_mapping():
    assert yahoo_symbol("BTCUSDT") == "BTC-USD" and yahoo_symbol("AAPL") == "AAPL" and yahoo_symbol("GC=F") == "GC=F"


def test_yahoo_bars_map_interval_and_clip_days():
    seen = {}

    def fetch(symbol, days, interval, **kw):
        seen.update(symbol=symbol, days=days, interval=interval)
        return frame(2)
    YahooProvider(fetch=fetch).get_bars("AAPL", "1h", 1000)
    assert seen == {"symbol": "AAPL", "days": 729, "interval": "60m"}
    YahooProvider(fetch=fetch).get_bars("BTCUSDT", "1w", 400)
    assert seen == {"symbol": "BTC-USD", "days": 400, "interval": "1wk"}


def test_yahoo_quote_reads_meta_and_flags_futures_delayed():
    payload = {"chart": {"result": [{"meta": {"regularMarketPrice": 2650.1, "regularMarketTime": int(NOW) - 900}}]}}
    p = YahooProvider(session=Session(Resp(200, payload)))
    qt = p.get_quote("GC=F")
    assert qt.price == 2650.1 and qt.delayed and qt.ts_ms == (int(NOW) - 900) * 1000
    assert not p.get_quote("AAPL").delayed
    empty = {"chart": {"result": [{"meta": {}}]}}
    assert YahooProvider(session=Session(Resp(200, empty))).get_quote("AAPL") is None


def test_default_chains_cover_every_kind():
    from core.market_data.registry import build_default_chains
    chains = build_default_chains()
    assert {"crypto", "stock", "etf", "index", "future", "fx"} <= set(chains)
    assert [p.name for p in chains["crypto"]] == ["binance", "binance_vision", "yahoo"]


def test_vision_provider_uses_mirror_host_for_quotes_and_bars(monkeypatch):
    from core.market_data.providers import binance as mod
    sess = Session(Resp(200, {"price": "1.5"}))
    p = mod.vision_provider(session=sess, clock=lambda: NOW)
    assert p.name == "binance_vision" and p.get_quote("ETHUSDT").source == "binance_vision"
    assert sess.calls[0][0] == "https://data-api.binance.vision/api/v3/ticker/price"
    urls = []
    monkeypatch.setattr(mod.kline_cache, "fetch_range_http", lambda s, i, a, b, url: urls.append(url) or [])

    def klines(symbol, interval, start, end, fetch=None):
        fetch(symbol, interval, start, end)
        return frame(1)
    mod.vision_provider(klines=klines, clock=lambda: NOW).get_bars("ETHUSDT", "1h", 1)
    assert urls == ["https://data-api.binance.vision/api/v3/klines"]


def test_kline_fetch_accepts_alternate_url():
    seen = []

    class R:
        status_code = 200
        def raise_for_status(self): pass
        def json(self): return [[0, "1", "2", "0.5", "1.5", "10"]]
    rows = REAL_FETCH_RANGE("BTCUSDT", "1m", 0, 60_000, get=lambda u, **k: seen.append(u) or R(), url="https://x/api/v3/klines")
    assert seen == ["https://x/api/v3/klines"] and rows[0][0] == 0
