"""core/market_data/hub.py (T11 slice S2a): HubState logic without I/O, plus one localhost websocket round trip.
Network-free apart from 127.0.0.1."""
from __future__ import annotations

import asyncio
import json
import socket

import pandas as pd
import pytest

from core.market_data import MarketData, MarketDataProvider, Quote
from core.market_data.hub import HubState, StreamHub, frame_to_bars, quote_status, session_time_ms, start_or_attach
from core.news_health import SourceHealthRegistry

T0_MS = 1_767_225_600_000  # 2026-01-01 00:00 UTC


def frame(n=3, freq="1min"):
    idx = pd.date_range("2026-01-01 00:00", periods=n, freq=freq, name="Datetime")  # tz-naive = UTC
    return pd.DataFrame({"Open": [1.0] * n, "High": [2.0] * n, "Low": [0.5] * n, "Close": [1.5] * n,
                         "Volume": [10.0] * n}, index=idx)


class Prov(MarketDataProvider):
    name, kinds, native_intervals = "fake", frozenset({"crypto"}), frozenset({"1m", "1d"})

    def __init__(self, bars=None):
        self.bars = frame() if bars is None else bars
        self.quotes = []          # list of (ts_ms, price); popped one per get_quote
        self.quote_calls = 0

    def get_bars(self, symbol, interval, days):
        return self.bars

    def get_quote(self, symbol):
        self.quote_calls += 1
        if not self.quotes:
            return None
        ts, px = self.quotes.pop(0)
        return Quote(symbol, px, ts, "fake")


def state(prov, now_ms=T0_MS + 3 * 60_000):
    health = SourceHealthRegistry(threshold=99, base_cooldown=1.0, clock=lambda: 0.0)
    m = MarketData({"crypto": [prov]}, health=health, kind_of=lambda s: "crypto", clock=lambda: now_ms / 1000,
                   quote_max_age={"crypto": None})
    return HubState(m, clock=lambda: now_ms / 1000)


def test_frame_to_bars_naive_and_aware_agree():
    naive = frame_to_bars(frame())
    aware = frame_to_bars(frame().tz_localize("UTC"))
    assert [b.t_ms for b in naive] == [T0_MS, T0_MS + 60_000, T0_MS + 120_000]
    assert [b.t_ms for b in aware] == [b.t_ms for b in naive]
    assert frame_to_bars(pd.DataFrame()) == []


def test_subscribe_returns_history_and_seeds_aggregator():
    st = state(Prov())
    msg = st.subscribe("c1", "btcusdt", "1m", days=1)
    assert msg["type"] == "history" and msg["symbol"] == "BTCUSDT" and msg["source"] == "fake"
    assert len(msg["bars"]) == 3 and msg["bars"][0] == [T0_MS, 1.0, 2.0, 0.5, 1.5, 10.0]
    assert st.aggs[("BTCUSDT", "1m")].current.t_ms == T0_MS + 120_000
    assert st.symbols() == ["BTCUSDT"]


def test_bad_interval_raises_value_error():
    with pytest.raises(ValueError):
        state(Prov()).subscribe("c1", "BTCUSDT", "1mo")


def test_tick_updates_forming_bar_then_closes_it():
    p = Prov()
    st = state(p)
    st.subscribe("c1", "BTCUSDT", "1m")
    p.quotes = [(T0_MS + 130_000, 3.0), (T0_MS + 185_000, 4.0)]
    msgs = [m for _, m in st.tick()]
    assert msgs[0]["type"] == "quote" and msgs[0]["price"] == 3.0
    assert msgs[1] == {"type": "bar", "symbol": "BTCUSDT", "interval": "1m",
                       "bar": [T0_MS + 120_000, 1.0, 3.0, 0.5, 3.0, 10.0], "closed": False}
    msgs = [m for _, m in st.tick()]
    closed = [m for m in msgs if m["type"] == "bar" and m["closed"]]
    forming = [m for m in msgs if m["type"] == "bar" and not m["closed"]]
    assert closed[0]["bar"][0] == T0_MS + 120_000 and closed[0]["bar"][4] == 3.0
    assert forming[0]["bar"] == [T0_MS + 180_000, 4.0, 4.0, 4.0, 4.0, 0.0]


def test_one_quote_poll_per_symbol_shared_by_intervals_and_clients():
    p = Prov(bars=frame(2))
    st = state(p)
    st.subscribe("c1", "BTCUSDT", "1m")
    st.subscribe("c2", "BTCUSDT", "5m")
    p.quotes = [(T0_MS + 130_000, 3.0)]
    out = st.tick()
    assert p.quote_calls == 1
    quote_recipients = [r for r, m in out if m["type"] == "quote"][0]
    assert quote_recipients == {"c1", "c2"}
    assert {m["interval"] for _, m in out if m["type"] == "bar"} == {"1m", "5m"}


def test_stale_quote_is_reported_but_never_moves_a_candle():
    p = Prov()
    st = state(p)
    st.md.quote_max_age = {"crypto": 60.0}
    st.subscribe("c1", "BTCUSDT", "1m")
    p.quotes = [(T0_MS, 9.0)]  # 3 minutes old at the fixed clock
    msgs = [m for _, m in st.tick()]
    assert [m["type"] for m in msgs] == ["quote"] and msgs[0]["stale"] is True
    assert st.aggs[("BTCUSDT", "1m")].current.close == 1.5


def test_unsubscribe_drops_aggregator_when_last_client_leaves():
    st = state(Prov())
    st.subscribe("c1", "BTCUSDT", "1m")
    st.subscribe("c2", "BTCUSDT", "1m")
    st.unsubscribe("c1")
    assert ("BTCUSDT", "1m") in st.aggs
    st.unsubscribe("c2", "BTCUSDT", "1m")
    assert st.aggs == {} and st.subs == {} and st.tick() == []


def test_hub_refuses_non_localhost():
    with pytest.raises(ValueError):
        StreamHub(market_data=object(), host="0.0.0.0", port=0)


def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def test_websocket_round_trip_and_second_owner_attaches():
    pytest.importorskip("websockets")
    from websockets.asyncio.client import connect

    p = Prov()
    p.quotes = [(T0_MS + 130_000, 3.0)] * 50
    st = state(p)
    port = _free_port()
    url, hub = start_or_attach(st.md, port=port, poll_s=0.05)
    assert hub is not None and url == f"ws://127.0.0.1:{port}"
    try:
        url2, hub2 = start_or_attach(st.md, port=port)   # port taken: attach, don't serve
        assert hub2 is None and url2 == url

        async def client():
            async with connect(url) as ws:
                await ws.send(json.dumps({"op": "nope"}))
                assert json.loads(await ws.recv())["type"] == "error"
                await ws.send(json.dumps({"op": "subscribe", "symbol": "BTCUSDT", "interval": "1m"}))
                first = json.loads(await asyncio.wait_for(ws.recv(), 5))
                assert first["type"] == "history" and len(first["bars"]) == 3   # history always arrives first
                seen = set()
                while seen != {"quote", "bar"}:
                    seen.add(json.loads(await asyncio.wait_for(ws.recv(), 5))["type"])

        asyncio.run(client())
    finally:
        hub.stop()


def test_client_leaving_during_quote_fetch_does_not_break_tick():
    """Reviewer #1: unsubscribe on the loop thread while tick() is mid-fetch in a worker thread."""
    p = Prov()
    st = state(p)
    st.subscribe("c1", "BTCUSDT", "1m")
    st.subscribe("c2", "BTCUSDT", "5m")
    real = p.get_quote

    def leaving_quote(symbol):
        st.unsubscribe("c2")            # last 5m client leaves: its key and aggregator are deleted mid-tick
        return real(symbol)

    p.get_quote = leaving_quote
    p.quotes = [(T0_MS + 130_000, 3.0)]
    out = st.tick()
    assert {m["interval"] for _, m in out if m["type"] == "bar"} == {"1m"}
    assert all(r == {"c1"} for r, _ in out)


def test_concurrent_subscribe_unsubscribe_and_tick_never_raise():
    import threading

    p = Prov()
    p.quotes = [(T0_MS + 130_000, 3.0)] * 10_000
    st = state(p)
    errors, stop = [], threading.Event()

    def churn():
        i = 0
        while not stop.is_set():
            st.add(f"c{i % 7}", "BTCUSDT", ("1m", "5m", "15m")[i % 3])
            st.unsubscribe(f"c{(i + 3) % 7}")
            i += 1

    t = threading.Thread(target=churn)
    t.start()
    try:
        for _ in range(500):
            try:
                st.tick()
            except Exception as exc:  # noqa: BLE001
                errors.append(exc)
    finally:
        stop.set()
        t.join()
    assert errors == []


def test_poll_loop_survives_a_failing_tick():
    """Reviewer #1: one exception in tick() must not end the server."""
    st = state(Prov())
    hub = StreamHub(market_data=st.md, port=0, poll_s=0.01)
    calls = []

    def bad_tick():
        calls.append(1)
        if len(calls) >= 3:
            hub._loop.call_soon_threadsafe(hub._stop.set)
        raise RuntimeError("boom")

    hub.state.has_subscribers = lambda: True
    hub.state.tick = bad_tick

    async def run():
        hub._loop = asyncio.get_running_loop()
        hub._stop = asyncio.Event()
        await asyncio.wait_for(hub._poll(), 5)

    asyncio.run(run())
    assert len(calls) >= 3


def test_start_returns_false_when_server_does_not_come_up_in_time(monkeypatch):
    """Reviewer #2: a timed-out start is not 'serving'."""
    hub = StreamHub(market_data=state(Prov()).md, port=0)

    async def never_ready():
        hub._stop = asyncio.Event()
        await asyncio.sleep(0.3)

    monkeypatch.setattr(hub, "_main", never_ready)
    assert hub.start(timeout=0.05) is False
    hub._thread.join(2)


def test_unsubscribe_normalises_symbol_and_interval():
    st = state(Prov())
    st.subscribe("c1", "BTCUSDT", "1m")
    st.unsubscribe("c1", " btcusdt ", " 1m ")
    assert st.subs == {} and st.aggs == {}


# ------------------------------------------------------------------ S2b: market hours, off-grid bars, polling rate
def stock_state(bars, now):
    """One stock provider; returns (state, provider, clock list whose [0] is 'now' in epoch seconds)."""
    p = Prov(bars=bars)
    p.kinds, p.native_intervals = frozenset({"stock"}), frozenset({"1h"})
    clock = [pd.Timestamp(now, tz="UTC").timestamp()]
    m = MarketData({"stock": [p]}, health=SourceHealthRegistry(threshold=99, base_cooldown=1.0, clock=lambda: 0.0),
                   kind_of=lambda s: "stock", clock=lambda: clock[0])
    return HubState(m, clock=lambda: clock[0]), p, clock


def nyse_hours(last=None):
    idx = list(pd.date_range("2026-12-28 14:30", periods=3, freq="1h")) + ([pd.Timestamp(last)] if last else [])
    n = len(idx)
    return pd.DataFrame({"Open": [1.0] * n, "High": [2.0] * n, "Low": [0.5] * n, "Close": [1.5] * n, "Volume": [10.0] * n},
                        index=pd.DatetimeIndex(idx, name="Datetime"))


def ms(s):
    return int(pd.Timestamp(s, tz="UTC").timestamp() * 1000)


def test_quote_status():
    assert quote_status(True, False, False, 5) == "Live" and quote_status(None, False, False, 5) == "Live"
    assert quote_status(True, False, True, 5) == "Delayed" and quote_status(True, False, False, 900) == "Delayed"
    assert quote_status(True, True, False, 5) == "Stale"
    assert quote_status(False, True, True, 9999) == "Market closed"


def test_hourly_stock_bars_at_half_past_keep_updating():
    st, p, _ = stock_state(nyse_hours(), "2026-12-28 17:10")
    st.subscribe("c", "AAPL", "1h")                       # bars at 14:30, 15:30, 16:30
    p.quotes = [(ms("2026-12-28 17:10"), 3.0)]
    bars = [m for _, m in st.tick() if m["type"] == "bar"]
    assert [(m["bar"][0], m["bar"][4], m["closed"]) for m in bars] == [(ms("2026-12-28 16:30"), 3.0, False)]


def test_trailing_price_now_row_is_folded_into_its_bar():
    st, _, _ = stock_state(nyse_hours(last="2026-12-28 17:12:33"), "2026-12-28 17:13")
    msg = st.subscribe("c", "AAPL", "1h")
    assert [b[0] for b in msg["bars"]][-1] == ms("2026-12-28 16:30") and len(msg["bars"]) == 3
    assert msg["bars"][-1][5] == 20.0
    st, _, _ = stock_state(nyse_hours(last="2026-12-28 17:42:33"), "2026-12-28 17:43")
    msg = st.subscribe("c", "AAPL", "1h")                  # first price of the next hour: its own bar, on the grid
    assert [b[0] for b in msg["bars"]][-1] == ms("2026-12-28 17:30") and len(msg["bars"]) == 4


def test_closed_market_says_so_and_does_not_move_the_candle():
    st, p, _ = stock_state(nyse_hours(), "2026-12-28 23:00")
    st.subscribe("c", "AAPL", "1h")
    p.quotes = [(ms("2026-12-28 21:30"), 9.0)]            # after-hours print
    msgs = [m for _, m in st.tick()]
    assert [m["type"] for m in msgs] == ["quote"]
    assert msgs[0]["status"] == "Market closed" and msgs[0]["market_open"] is False


def test_stock_quotes_are_polled_slowly_and_a_new_viewer_gets_one_at_once():
    st, p, clock = stock_state(nyse_hours(), "2026-12-28 17:10")
    p.quotes = [(ms("2026-12-28 17:10"), 3.0)] * 9
    st.subscribe("c", "AAPL", "1h")
    for _ in range(5):                                     # 0, 2, 4, 6, 8 s: one poll
        st.tick()
        clock[0] += 2
    assert p.quote_calls == 1
    st.tick()                                              # 10 s
    assert p.quote_calls == 2
    st.subscribe("d", "AAPL", "1h")
    st.tick()
    assert p.quote_calls == 3
    clock[0] = ms("2026-12-28 22:00") / 1000
    st.tick()
    clock[0] += 30
    st.tick()                                              # closed: once a minute
    assert p.quote_calls == 4


@pytest.mark.parametrize("stamp", ["2026-12-28 21:00:00", "2026-12-28 21:02:10"])
def test_closing_print_lands_in_the_last_bar_of_the_session(stamp):
    st, p, _ = stock_state(nyse_hours(), "2026-12-28 21:05")
    st.subscribe("c", "AAPL", "1h")
    p.quotes = [(ms(stamp), 9.0)]
    forming = [m["bar"] for _, m in st.tick() if m["type"] == "bar" and not m["closed"]]
    assert forming[0][0] == ms("2026-12-28 20:30") and forming[0][4] == 9.0
    assert session_time_ms("stock", ms(stamp)) == ms("2026-12-28 21:00") - 1      # a 1m chart gets no extra 16:00 bar


def test_prices_well_after_the_close_are_outside_the_session():
    assert session_time_ms("stock", ms("2026-12-28 21:06")) is None and session_time_ms("crypto", 5) == 5
