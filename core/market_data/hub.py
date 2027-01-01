"""Local market data stream hub (board T11, slice S2a). Proposal: docs/proposals/unified_market_data.md.

One process owns ``ws://127.0.0.1:<port>`` (default 8765, env ``MARKET_HUB_PORT``); every chart, in the desktop app or
Dash, subscribes to it instead of running its own fetch loop, so all views show the same price from the same source.

Protocol (JSON text frames):
    client -> {"op": "subscribe", "symbol": "BTCUSDT", "interval": "1m", "days": 2}
    hub    -> {"type": "history", "symbol", "interval", "bars": [[t_ms, o, h, l, c, v], ...], "source", "delayed", "attempts"}
    hub    -> {"type": "bar", "symbol", "interval", "bar": [t_ms, o, h, l, c, v], "closed": false}   (every poll)
    hub    -> {"type": "quote", "symbol", "price", "ts_ms", "age_s", "source", "delayed", "stale",
               "market_open": true|false|null, "status": "Live"|"Delayed"|"Stale"|"Market closed"}
    client -> {"op": "unsubscribe", "symbol": "BTCUSDT", "interval": "1m"}
    hub    -> {"type": "error", "message": ...}   (bad request; the connection stays open)

S2a limits: live bars are built from POLLED quotes (``poll_s``, default 2 s), so their volume is 0 and a bar's high/low
only sees the polled prices; true trade streams come with S3. A closed bar is final (BarAggregator rule). One quote poll
per symbol is shared by every subscriber and interval; only crypto is polled every ``poll_s``, other kinds every 10 s
(60 s while their market is closed), because their free source (Yahoo) rate-limits. All times are UTC. Localhost only; there is no auth, so never bind it elsewhere.
"""
from __future__ import annotations

import asyncio
import json
import os
import threading
import time
from typing import Dict, List, Optional, Set, Tuple

from core.logger import logger
from core.market_data.aggregator import BarAggregator, align_bars, parse_interval
from core.market_data.models import Bar
from core.market_data.sessions import market_open

DEFAULT_PORT = 8765
HOST = "127.0.0.1"
MAX_HISTORY_DAYS = 400.0
POLL_OPEN_S = 10.0         # non-crypto quotes: seconds between polls while the market is open / closed
POLL_CLOSED_S = 60.0
CLOSE_GRACE_MIN = 5        # a price this many minutes after the close is still the closing price
LIVE_MAX_AGE_S = 120.0     # an older price in an open market is not called "Live"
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


def quote_status(is_open: Optional[bool], stale: bool, delayed: bool, age_s: float) -> str:
    """The badge every front end shows next to a price. Closed wins: an old price is the right one after the close."""
    if is_open is False:
        return "Market closed"
    if stale:
        return "Stale"
    return "Delayed" if delayed or age_s > LIVE_MAX_AGE_S else "Live"


def session_time_ms(kind: str, ts_ms: int) -> Optional[int]:
    """The time at which a price counts for candles, or None if it is from outside the session. The official close prints at
    or just after the bell (NYSE closing auction), so it counts for the last moment of the session, not for a new bar."""
    if market_open(kind, ts_ms / 1000.0) is not False:
        return ts_ms
    minute = ts_ms // 60_000
    for m in range(minute - 1, minute - 1 - CLOSE_GRACE_MIN, -1):
        if market_open(kind, m * 60.0):
            return (m + 1) * 60_000 - 1
    return None


class HubState:
    """Everything the hub knows, without any I/O: subscriptions, one aggregator per (symbol, interval), last quote.

    The async server only moves JSON between sockets and this object, so the logic is testable without a network.
    """

    def __init__(self, market_data, clock=time.time):
        self.md = market_data
        self.clock = clock
        self.aggs: Dict[Key, BarAggregator] = {}
        self.subs: Dict[Key, Set[object]] = {}
        self._next_poll: Dict[str, float] = {}      # symbol -> earliest time of its next quote poll
        # subscribe/tick run in worker threads (asyncio.to_thread), add/unsubscribe on the event loop: every read or
        # write of subs/aggs holds this lock. Network calls (get_bars/get_quote) happen outside it.
        self._lock = threading.RLock()

    def subscribe(self, client, symbol: str, interval: str, days: float = 2.0, register: bool = True) -> dict:
        """History message for (symbol, interval). ``register=False`` lets the server send history before live
        updates can reach the client (it calls ``add`` after sending)."""
        symbol, interval = str(symbol).strip().upper(), str(interval).strip()
        parse_interval(interval)  # ValueError on a bad interval -> error message to the client
        days = max(0.01, min(float(days), MAX_HISTORY_DAYS))
        key = (symbol, interval)
        res = self.md.get_bars(symbol, interval, days=days)
        bars, offset = align_bars(frame_to_bars(res.df), interval)
        with self._lock:
            if key not in self.aggs:
                agg = BarAggregator(interval, offset)
                if bars:
                    agg.seed(bars[-1])
                self.aggs[key] = agg
        if register:
            self.add(client, symbol, interval)
        return {"type": "history", "symbol": symbol, "interval": interval, "bars": [_bar_list(b) for b in bars],
                "source": res.source, "delayed": bool(res.delayed), "index_tz": res.index_tz,
                "attempts": [list(a) for a in res.attempts]}

    def add(self, client, symbol: str, interval: str) -> None:
        key = (str(symbol).strip().upper(), str(interval).strip())
        with self._lock:
            if key not in self.aggs:
                self.aggs[key] = BarAggregator(key[1])
            self.subs.setdefault(key, set()).add(client)
            self._next_poll.pop(key[0], None)           # a new viewer gets a price now, not at the next slow poll

    def unsubscribe(self, client, symbol: Optional[str] = None, interval: Optional[str] = None) -> None:
        sym = None if symbol is None else str(symbol).strip().upper()
        ivl = None if interval is None else str(interval).strip()
        with self._lock:
            for key in list(self.subs):
                if sym is not None and (key[0] != sym or (ivl is not None and key[1] != ivl)):
                    continue
                self.subs[key].discard(client)
                if not self.subs[key]:
                    del self.subs[key]
                    self.aggs.pop(key, None)

    def has_subscribers(self) -> bool:
        with self._lock:
            return bool(self.subs)

    def symbols(self) -> List[str]:
        with self._lock:
            return sorted({s for s, _ in self.subs})

    def tick(self) -> List[Tuple[Set[object], dict]]:
        """Poll one quote per subscribed symbol and return (recipients, message) pairs to send."""
        out: List[Tuple[Set[object], dict]] = []
        now = self.clock()
        for symbol in self.symbols():
            kind = self.md.kind_of(symbol)
            is_open = market_open(kind, now)
            with self._lock:
                if now < self._next_poll.get(symbol, 0.0):
                    continue
                if kind != "crypto":
                    self._next_poll[symbol] = now + (POLL_CLOSED_S if is_open is False else POLL_OPEN_S)
            try:
                qr = self.md.get_quote(symbol)
            except Exception as exc:  # noqa: BLE001 -- MarketData should not raise, but a hub must never die on one symbol
                logger.warning("market hub: quote %s failed: %s", symbol, type(exc).__name__)
                continue
            if not qr.ok:
                continue
            q = qr.quote
            with self._lock:  # snapshot: a client may have left while the quote was being fetched
                live = {k: (set(self.subs[k]), self.aggs.get(k)) for k in self.subs if k[0] == symbol}
            everyone = set().union(*(r for r, _ in live.values())) if live else set()
            if not everyone:
                continue
            age = q.age_s(now)
            out.append((everyone, {"type": "quote", "symbol": symbol, "price": q.price, "ts_ms": int(q.ts_ms),
                                   "age_s": round(age, 3), "source": q.source, "delayed": bool(q.delayed),
                                   "stale": bool(qr.stale), "market_open": is_open,
                                   "status": quote_status(is_open, bool(qr.stale), bool(q.delayed), age)}))
            t_ms = session_time_ms(kind, int(q.ts_ms))
            if qr.stale or t_ms is None:
                continue  # neither a stale price nor a print from outside the session may move a live candle
            for key, (recipients, agg) in live.items():
                if agg is None:
                    continue
                with self._lock:
                    forming, closed = agg.on_trade(t_ms, q.price, 0.0)
                if closed is not None:
                    out.append((recipients, {"type": "bar", "symbol": symbol, "interval": key[1],
                                                      "bar": _bar_list(closed), "closed": True}))
                if forming is not None:
                    out.append((recipients, {"type": "bar", "symbol": symbol, "interval": key[1],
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
            if self.state.has_subscribers():
                try:
                    batch = await asyncio.to_thread(self.state.tick)
                except Exception:  # noqa: BLE001 -- one bad tick must never stop the feed for every chart
                    logger.exception("market hub: tick failed; continuing")
                    batch = []
                for recipients, msg in batch:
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
        """Start serving. Returns False (and serves nothing) if the port is taken (another app already owns the hub) or
        the server did not come up within ``timeout``."""
        self._loop = asyncio.new_event_loop()
        self._thread = threading.Thread(target=self._loop.run_until_complete, args=(self._main(),),
                                        name="market-hub", daemon=True)
        self._thread.start()
        if not self._ready.wait(timeout):
            logger.warning("market hub: %s did not start within %.1f s", self.url, timeout)
            return False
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
    """First app to call this owns the hub; later ones get (url, None) and simply connect to the url.

    Caveat: (url, None) also comes back when an unrelated program holds the port, so a client must check that the first
    reply to a subscribe is a ``history`` or ``error`` message (the chart page, dash_app/assets/chart/chart.js, does)."""
    hub = StreamHub(market_data, port=port, poll_s=poll_s)
    return (hub.url, hub) if hub.start() else (hub.url, None)
