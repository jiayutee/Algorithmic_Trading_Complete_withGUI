"""Local market data stream hub (board T11, slice S2a). Proposal: docs/proposals/unified_market_data.md.

One process owns ``ws://127.0.0.1:<port>`` (default 8765, env ``MARKET_HUB_PORT``); every chart, in the desktop app or
Dash, subscribes to it instead of running its own fetch loop, so all views show the same price from the same source.

Protocol (JSON text frames):
    client -> {"op": "subscribe", "symbol": "BTCUSDT", "interval": "1m", "days": 2}
    hub    -> {"type": "history", "symbol", "interval", "bars": [[t_ms, o, h, l, c, v], ...], "source", "delayed", "attempts"}
    hub    -> {"type": "bar", "symbol", "interval", "bar": [t_ms, o, h, l, c, v], "closed": false}   (every poll)
    hub    -> {"type": "quote", "symbol", "price", "ts_ms", "age_s", "source", "delayed", "stale"}
    client -> {"op": "unsubscribe", "symbol": "BTCUSDT", "interval": "1m"}
    hub    -> {"type": "error", "message": ...}   (bad request; the connection stays open)

S2a limits: live bars are built from POLLED quotes (``poll_s``, default 2 s), so their volume is 0 and a bar's high/low
only sees the polled prices; true trade streams come with S3. A closed bar is final (BarAggregator rule). One quote poll
per symbol is shared by every subscriber and interval. Localhost only; there is no auth, so never bind it elsewhere.
"""
from __future__ import annotations

import asyncio
import json
import os
import threading
import time
from typing import Dict, List, Optional, Set, Tuple

from core.logger import logger
from core.market_data.aggregator import BarAggregator, parse_interval
from core.market_data.models import Bar

DEFAULT_PORT = 8765
HOST = "127.0.0.1"
MAX_HISTORY_DAYS = 400.0
Key = Tuple[str, str]  # (symbol, interval)


def _bar_list(b: Bar) -> list:
    return [int(b.t_ms), float(b.open), float(b.high), float(b.low), float(b.close), float(b.volume)]


def frame_to_bars(df) -> List[Bar]:
    """OHLCV frame -> Bars (UTC epoch ms). A tz-naive index is taken as UTC; an exchange-local aware index is converted."""
    if df is None or df.empty:
        return []
    idx = df.index
    idx = idx.tz_localize("UTC") if idx.tz is None else idx.tz_convert("UTC")
    t_ms = idx.as_unit("ns").asi8 // 10**6
    return [Bar(int(t), float(o), float(h), float(lo), float(c), float(v))
            for t, o, h, lo, c, v in zip(t_ms, df["Open"], df["High"], df["Low"], df["Close"], df["Volume"].fillna(0.0))]


class HubState:
    """Everything the hub knows, without any I/O: subscriptions, one aggregator per (symbol, interval), last quote.

    The async server only moves JSON between sockets and this object, so the logic is testable without a network.
    """

    def __init__(self, market_data, clock=time.time):
        self.md = market_data
        self.clock = clock
        self.aggs: Dict[Key, BarAggregator] = {}
        self.subs: Dict[Key, Set[object]] = {}

    def subscribe(self, client, symbol: str, interval: str, days: float = 2.0, register: bool = True) -> dict:
        """History message for (symbol, interval). ``register=False`` lets the server send history before live
        updates can reach the client (it calls ``add`` after sending)."""
        symbol, interval = str(symbol).strip().upper(), str(interval).strip()
        parse_interval(interval)  # ValueError on a bad interval -> error message to the client
        days = max(0.01, min(float(days), MAX_HISTORY_DAYS))
        key = (symbol, interval)
        res = self.md.get_bars(symbol, interval, days=days)
        bars = frame_to_bars(res.df)
        if key not in self.aggs:
            agg = BarAggregator(interval)
            if bars:
                agg.seed(bars[-1])
            self.aggs[key] = agg
        if register:
            self.add(client, symbol, interval)
        # index_tz "exchange-local" (Yahoo): times were read as UTC, so stock bars are offset by the exchange's UTC
        # offset until the hub normalises them (S2b). The flag lets the chart say so.
        return {"type": "history", "symbol": symbol, "interval": interval, "bars": [_bar_list(b) for b in bars],
                "source": res.source, "delayed": bool(res.delayed), "index_tz": res.index_tz,
                "attempts": [list(a) for a in res.attempts]}

    def add(self, client, symbol: str, interval: str) -> None:
        key = (str(symbol).strip().upper(), str(interval).strip())
        if key not in self.aggs:
            self.aggs[key] = BarAggregator(key[1])
        self.subs.setdefault(key, set()).add(client)

    def unsubscribe(self, client, symbol: Optional[str] = None, interval: Optional[str] = None) -> None:
        for key in list(self.subs):
            if symbol is not None and (key[0] != str(symbol).upper() or (interval is not None and key[1] != interval)):
                continue
            self.subs[key].discard(client)
            if not self.subs[key]:
                del self.subs[key]
                self.aggs.pop(key, None)

    def symbols(self) -> List[str]:
        return sorted({s for s, _ in self.subs})

    def tick(self) -> List[Tuple[Set[object], dict]]:
        """Poll one quote per subscribed symbol and return (recipients, message) pairs to send."""
        out: List[Tuple[Set[object], dict]] = []
        now = self.clock()
        for symbol in self.symbols():
            try:
                qr = self.md.get_quote(symbol)
            except Exception as exc:  # noqa: BLE001 -- MarketData should not raise, but a hub must never die on one symbol
                logger.warning("market hub: quote %s failed: %s", symbol, type(exc).__name__)
                continue
            keys = [k for k in self.subs if k[0] == symbol]
            everyone = set().union(*(self.subs[k] for k in keys)) if keys else set()
            if not qr.ok:
                continue
            q = qr.quote
            out.append((everyone, {"type": "quote", "symbol": symbol, "price": q.price, "ts_ms": int(q.ts_ms),
                                   "age_s": round(q.age_s(now), 3), "source": q.source, "delayed": bool(q.delayed),
                                   "stale": bool(qr.stale)}))
            if qr.stale:
                continue  # a stale price must not move a live candle
            for key in keys:
                forming, closed = self.aggs[key].on_trade(int(q.ts_ms), q.price, 0.0)
                if closed is not None:
                    out.append((set(self.subs[key]), {"type": "bar", "symbol": symbol, "interval": key[1],
                                                      "bar": _bar_list(closed), "closed": True}))
                if forming is not None:
                    out.append((set(self.subs[key]), {"type": "bar", "symbol": symbol, "interval": key[1],
                                                      "bar": _bar_list(forming), "closed": False}))
        return out


class StreamHub:
    """Runs HubState behind a websocket server on a background thread with its own event loop."""

    def __init__(self, market_data=None, host: str = HOST, port: Optional[int] = None, poll_s: float = 2.0):
        if market_data is None:
            from core.market_data.registry import default_market_data
            market_data = default_market_data()
        if host not in ("127.0.0.1", "localhost", "::1"):
            raise ValueError("the market hub has no auth: bind it to localhost only")
        self.state = HubState(market_data)
        self.host = host
        self.port = int(port if port is not None else os.environ.get("MARKET_HUB_PORT", DEFAULT_PORT))
        self.poll_s = float(poll_s)
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._thread: Optional[threading.Thread] = None
        self._stop: Optional[asyncio.Event] = None
        self._ready = threading.Event()
        self._error: Optional[BaseException] = None

    @property
    def url(self) -> str:
        return f"ws://{self.host}:{self.port}"

    # ------------------------------------------------------------ server side
    async def _send(self, ws, msg: dict) -> None:
        try:
            await ws.send(json.dumps(msg))
        except Exception:  # noqa: BLE001 -- a closed client is dropped on its own handler's exit
            pass

    async def _handler(self, ws) -> None:
        try:
            async for raw in ws:
                try:
                    req = json.loads(raw)
                    op = req.get("op")
                    if op == "subscribe":
                        msg = await asyncio.to_thread(self.state.subscribe, ws, req["symbol"], req.get("interval", "1m"),
                                                      req.get("days", 2.0), False)
                        await self._send(ws, msg)
                        self.state.add(ws, msg["symbol"], msg["interval"])
                        continue
                    elif op == "unsubscribe":
                        self.state.unsubscribe(ws, req.get("symbol"), req.get("interval"))
                        continue
                    else:
                        msg = {"type": "error", "message": f"unknown op {op!r}"}
                except (ValueError, KeyError, TypeError) as exc:
                    msg = {"type": "error", "message": f"{type(exc).__name__}: {exc}"}
                await self._send(ws, msg)
        finally:
            self.state.unsubscribe(ws)

    async def _poll(self) -> None:
        while not self._stop.is_set():
            if self.state.subs:
                for recipients, msg in await asyncio.to_thread(self.state.tick):
                    for ws in list(recipients):
                        await self._send(ws, msg)
            try:
                await asyncio.wait_for(self._stop.wait(), timeout=self.poll_s)
            except asyncio.TimeoutError:
                pass

    async def _main(self) -> None:
        from websockets.asyncio.server import serve
        self._stop = asyncio.Event()
        try:
            server = await serve(self._handler, self.host, self.port)
        except OSError as exc:
            self._error = exc
            self._ready.set()
            return
        if self.port == 0:
            self.port = server.sockets[0].getsockname()[1]
        self._ready.set()
        async with server:
            await self._poll()

    # ------------------------------------------------------------ lifecycle
    def start(self, timeout: float = 5.0) -> bool:
        """Start serving. Returns False (and serves nothing) if the port is taken: another app already owns the hub."""
        self._loop = asyncio.new_event_loop()
        self._thread = threading.Thread(target=self._loop.run_until_complete, args=(self._main(),),
                                        name="market-hub", daemon=True)
        self._thread.start()
        self._ready.wait(timeout)
        if self._error is not None:
            logger.info("market hub: %s already in use (%s); attach as a client", self.url, self._error)
            return False
        logger.info("market hub serving on %s", self.url)
        return True

    def stop(self, timeout: float = 5.0) -> None:
        if self._loop is not None and self._stop is not None:
            self._loop.call_soon_threadsafe(self._stop.set)
        if self._thread is not None:
            self._thread.join(timeout)


def start_or_attach(market_data=None, port: Optional[int] = None, poll_s: float = 2.0) -> Tuple[str, Optional[StreamHub]]:
    """First app to call this owns the hub; later ones get (url, None) and simply connect to the url."""
    hub = StreamHub(market_data, port=port, poll_s=poll_s)
    return (hub.url, hub) if hub.start() else (hub.url, None)
