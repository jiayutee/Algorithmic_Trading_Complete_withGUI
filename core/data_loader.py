import pandas as pd
import ccxt
import websocket
import json
import threading
import time
import os
from datetime import datetime, timedelta
from queue import Queue
import requests
from core.news_pipeline import get_default_news_pipeline
from core.logger import logger
from core.yf_session import download_with_retry, fetch_earnings_dates_with_retry


def _to_float_or_none(value):
    """Convert a pandas cell to float, or None for NaN/missing (pd.isna(None) is False, so check both)."""
    if value is None:
        return None
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


NEWS_FEATURE_COLUMNS = [
    'positive', 'negative', 'neutral', 'sentiment_confidence', 'sentiment_balance',
    'sentiment_magnitude', 'impact_score', 'source_reliability', 'news_count',
    'headline_count', 'source_count', 'news_flow_ratio', 'event_earnings',
    'event_guidance', 'event_mna', 'event_analyst', 'event_macro', 'event_regulatory',
    'event_product', 'event_litigation', 'event_dividend', 'event_general',
]


class DataLoader:
    """
    Manages data loading from various sources (Historical, Live, FinRL)
    and handles real-time data streaming via WebSockets.
    """
    def __init__(self, live_api_key=None, live_secret_key=None, kucoin_key=None, kucoin_secret=None, binance_key=None, binance_secret=None):
        """
        Initialize DataLoader with optional API keys.
        """
        # Crypto exchanges
        self.kucoin_connector = None
        self.binance_connector = None
        
        # Always initialize a public instance for historical data if keys not provided
        self.binance_public = ccxt.binance({
            'enableRateLimit': True,
            'options': {'defaultType': 'spot'}
        })

        if kucoin_key and kucoin_secret:
            self.kucoin_connector = ccxt.kucoin({
                'apiKey': kucoin_key,
                'secret': kucoin_secret,
                'enableRateLimit': True,
            })
            
        if binance_key and binance_secret:
            self.binance_connector = ccxt.binance({
                'apiKey': binance_key,
                'secret': binance_secret,
                'enableRateLimit': True,
            })
        else:
            self.binance_connector = self.binance_public
        
        # Real-time streaming attributes
        self.realtime_queue = Queue()
        self.active_symbol = None
        self.ws_thread = None
        self.ws_connected = False
        self.ws = None
        self._callback = None
        # Reconnect / heartbeat state
        self._stream_active = False          # True while stream should remain alive
        self._stop_event = threading.Event() # wakes sleeping reconnect/heartbeat loops
        self._last_message_time = None       # epoch time of last received WS message
        self._reconnect_delay = 1.0          # current backoff delay (seconds)
        self._heartbeat_thread = None        # monitors message freshness
        # WebSocket tunables — exposed as instance attrs so tests can override them
        self._ws_reconnect_initial = 1.0     # first backoff delay (seconds)
        self._ws_reconnect_max = 30.0        # maximum backoff cap
        self._ws_heartbeat_interval = 5.0    # liveness check frequency (seconds)
        self._ws_heartbeat_staleness = 60.0  # seconds without a message → force reconnect
        self._ws_connect_timeout = 10        # seconds to wait for initial on_open
        self.news_pipeline = get_default_news_pipeline()

    def load_data(self, symbol, source="Historical", live=False, days=365, interval='1d', include_news=True):
        """
        Load data from various sources.
        
        Args:
            symbol (str): Ticker symbol.
            source (str): Data source ("Historical", "FinRL-Yahoo").
            live (bool): If True, loads recent data (previously 'live').
            days (int): Number of days of history.
            interval (str): Candle interval ('1m', '1h', '1d').
            include_news (bool): Merge news sentiment/event features into the frame
                (slow: scrapes sources + scores headlines). False returns candles
                with those columns zero-filled.

        Returns:
            pd.DataFrame: OHLCV data.
        """
        logger.info(f"Loading data... Symbol: {symbol}, Source: {source}, Days: {days}, Interval: {interval}")
        
        if source == "FinRL-Yahoo":
            df = self._get_finrl_data(symbol, days, interval)
        elif live:
            df = self._get_recent_data(symbol, days, interval)
        else:
            df = self._get_historical_data(symbol, days, interval)

        # News and event feature integration. Scraping the news sources and
        # scoring headlines takes tens of seconds when sources are rate-limited,
        # so callers that only need candles (e.g. the Dash chart) can skip it;
        # the sentiment/event columns are then zero-filled so the schema is
        # identical either way.
        if not include_news:
            if df is not None:
                self._fill_missing_news_columns(df)
            return df

        logger.info(f"Fetching news and event features for {symbol}...")
        try:
            news_df = self.news_pipeline.fetch_news_dataframe(symbol)
            if not news_df.empty:
                df = self.news_pipeline.merge_features_into_prices(df, news_df, interval=interval, symbol=symbol)
                logger.info("News sentiment and event features merged successfully.")
            else:
                self._fill_missing_news_columns(df)
                logger.info("No news and event data found.")
        except Exception as e:
            logger.error(f"Error fetching news and event data: {e}")
            for column in NEWS_FEATURE_COLUMNS:
                df[column] = 0

        return df

    @staticmethod
    def _fill_missing_news_columns(df):
        for column in NEWS_FEATURE_COLUMNS:
            if column not in df.columns:
                df[column] = 0

    def _get_finrl_data(self, symbol, days=3650, interval='1d'):
        """Get data simulating FinRL's YahooDownloader using internal method"""
        if symbol == 'BTCUSDT':
            symbol = 'BTC-USD'
        return self._get_yahoo_historical(symbol, days, interval)

    def _get_historical_data(self, symbol, days, interval='1d'):
        """Get historical data with crypto priority using ccxt for crypto"""
        is_crypto = "USDT" in symbol.upper()

        if is_crypto:
            try:
                return self._get_binance_historical(symbol, days, interval)
            except Exception as e:
                logger.error(f"Binance historical failed: {e}")
                # Fall back to KuCoin if configured
                if self.kucoin_connector:
                    return self._get_kucoin_historical(symbol, days, interval)
                else:
                    # Final fallback to Yahoo Finance for crypto-USD pairs
                    return self._get_yahoo_crypto_historical(symbol, days, interval)
        else:
            # Stocks: intraday history is short at the source (Yahoo: 1m 7 days, 5-30m ~60, 1h ~2 years). Ask for what exists,
            # so OpenBB is not sent a doomed range first and a 1h request is not cut to the 1-minute limit.
            from core.chart_window import plan_window
            days = plan_window(interval, days, crypto=False).days
            # Stocks — try OpenBB first (unified provider interface), fall back to yfinance
            # BACKUP NOTE: original _get_yahoo_historical call is preserved below as fallback.
            try:
                return self._get_openbb_historical(symbol, days, interval)
            except Exception as e:
                logger.warning("OpenBB data fetch failed (%s), falling back to Yahoo Finance: %s", symbol, e)
                # BACKUP (original): return self._get_yahoo_historical(symbol, days, interval)
                return self._get_yahoo_historical(symbol, days, interval)

    def _get_binance_historical(self, symbol, days, interval):
        """Binance history through the on-disk candle cache: a range is downloaded once (in parallel pages), later requests
        read the file and a refresh fetches only the candles that closed since. Falls back to the plain CCXT loop for
        intervals the REST klines API does not offer or if the cached path fails."""
        from core.kline_cache import BINANCE_INTERVALS, get_klines
        from core.chart_window import interval_seconds
        if interval in BINANCE_INTERVALS:
            try:
                now_ms = int(time.time() * 1000)
                step_ms = interval_seconds(interval) * 1000
                df = get_klines(symbol, interval, now_ms - int(days) * 86_400_000, now_ms + step_ms)
                if df is not None and not df.empty:
                    logger.info(f"Binance candles for {symbol} {interval}: {len(df)} bars (cache-backed)")
                    return df
            except Exception as exc:  # noqa: BLE001 -- the plain CCXT path below is the safety net
                logger.warning(f"Cached Binance history failed for {symbol} {interval} ({type(exc).__name__}: {exc}); using CCXT")
        return self._get_binance_historical_ccxt(symbol, days, interval)

    def get_older_candles(self, symbol, interval, before, bars=1000, oldest_allowed=None):
        """The ``bars`` candles that precede ``before`` (a timestamp), for scroll-back loading; empty frame if none.
        Crypto only (Binance, cached). ``oldest_allowed`` (a timestamp) is a floor: nothing older is returned."""
        from core.kline_cache import BINANCE_INTERVALS, get_klines
        from core.chart_window import older_chunk_range
        if interval not in BINANCE_INTERVALS or "USDT" not in str(symbol).upper():
            return pd.DataFrame(columns=["Open", "High", "Low", "Close", "Volume"])
        before_ms = int(pd.Timestamp(before).tz_localize(None).value // 10**6) if pd.Timestamp(before).tzinfo is None \
            else int(pd.Timestamp(before).tz_convert("UTC").tz_localize(None).value // 10**6)
        start_ms, end_ms = older_chunk_range(before_ms, interval, bars)
        if oldest_allowed is not None:
            floor_ms = int(pd.Timestamp(oldest_allowed).tz_localize(None).value // 10**6) if pd.Timestamp(oldest_allowed).tzinfo is None \
                else int(pd.Timestamp(oldest_allowed).tz_convert("UTC").tz_localize(None).value // 10**6)
            start_ms = max(start_ms, floor_ms)
        if start_ms >= end_ms:
            return pd.DataFrame(columns=["Open", "High", "Low", "Close", "Volume"])
        return get_klines(symbol, interval, start_ms, end_ms)

    def _get_binance_historical_ccxt(self, symbol, days, interval):
        """Get historical data from Binance using CCXT (sequential 1,000-bar pages, no cache)"""
        logger.info(f"Fetching {interval} data for {symbol} from Binance via CCXT for last {days} days")
        
        # Calculate start timestamp in milliseconds
        since = int(self.binance_public.milliseconds() - (days * 24 * 60 * 60 * 1000))
        
        all_ohlcv = []
        limit = 1000
        
        while True:
            try:
                ohlcv = self.binance_public.fetch_ohlcv(symbol, timeframe=interval, since=since, limit=limit)
                if not ohlcv:
                    break
                    
                all_ohlcv.extend(ohlcv)
                
                # Check if we reached current time
                last_timestamp = ohlcv[-1][0]
                since = last_timestamp + 1
                
                if len(ohlcv) < limit:
                    break
                    
                time.sleep(self.binance_public.rateLimit / 1000) # Respect rate limits
                
            except Exception as e:
                logger.warning(f"Failed to fetch batch from Binance for {symbol} (will retry/fallback): "
                               f"{type(e).__name__}: {str(e)[:200]}")
                break
                
        if not all_ohlcv:
            raise ValueError(f"No data returned from Binance for {symbol}")
            
        df = pd.DataFrame(all_ohlcv, columns=['Datetime', 'Open', 'High', 'Low', 'Close', 'Volume'])
        df['Datetime'] = pd.to_datetime(df['Datetime'], unit='ms')
        df.set_index('Datetime', inplace=True)
        
        # Ensure proper types
        df = df.astype(float)
        
        logger.info(f"Binance CCXT data loaded: {len(df)} candles for {symbol}")
        return df

    def _get_kucoin_historical(self, symbol, days, interval):
        """Get historical data from KuCoin"""
        try:
            logger.info(f"Fetching crypto historical data from KuCoin for {symbol}...")
            kucoin_symbol = symbol.replace("USDT", "/USDT")
            
            # Fetch OHLCV data
            ohlcv = self.kucoin_connector.fetch_ohlcv(kucoin_symbol, interval, limit=days) # CCXT handles some pagination
            
            if not ohlcv:
                raise ValueError(f"No data returned from KuCoin for {symbol}")

            df = pd.DataFrame(ohlcv, columns=['Datetime', 'Open', 'High', 'Low', 'Close', 'Volume'])
            df['Datetime'] = pd.to_datetime(df['Datetime'], unit='ms')
            df.set_index('Datetime', inplace=True)
            df = df.astype(float)
            logger.info(f"KuCoin historical data loaded: {len(df)} candles for {symbol}")
            return df
        except Exception as e:
            logger.error(f"KuCoin historical data failed: {e}")
            raise

    def _get_yahoo_crypto_historical(self, symbol, days, interval):
        """Fallback to Yahoo Finance for crypto (converts BTCUSDT to BTC-USD)"""
        yahoo_symbol = self._yahoo_crypto_symbol(symbol)
        return self._get_yahoo_historical(yahoo_symbol, days, interval)

    @staticmethod
    def _yahoo_crypto_symbol(symbol):
        """BTCUSDT -> BTC-USD for any <BASE>USDT pair. The old four-entry map left BNBUSDT (and the other collected
        coins) without a fallback, so a Binance failure for them ended in an empty download."""
        sym = str(symbol or "")
        if sym.upper().endswith("USDT") and len(sym) > 4:
            return sym[:-4].upper() + "-USD"
        return sym

    def _get_openbb_historical(self, symbol: str, days: int, interval: str = "1d") -> pd.DataFrame:
        """Fetch OHLCV data via OpenBB Platform (provider: yfinance by default).

        OpenBB normalises column names and handles provider switching transparently.
        Set OPENBB_EQUITY_PROVIDER in .env to switch provider (e.g. "polygon", "fmp").

        BACKUP NOTE: _get_yahoo_historical is still used as fallback if this fails.
        """
        from openbb import obb

        provider = os.getenv("OPENBB_EQUITY_PROVIDER", "yfinance").strip()

        # Map internal interval aliases to OpenBB/yfinance format
        interval_map = {
            "1m": "1m", "5m": "5m", "15m": "15m", "30m": "30m",
            "1h": "1h", "60m": "60m", "1d": "1d", "1wk": "1W",
        }
        obb_interval = interval_map.get(interval, "1d")

        end_date = datetime.now()
        start_date = end_date - timedelta(days=days)

        logger.info("OpenBB: fetching %s %s data for %s (provider=%s)", interval, symbol, days, provider)

        result = obb.equity.price.historical(
            symbol,
            start_date=start_date.strftime("%Y-%m-%d"),
            end_date=end_date.strftime("%Y-%m-%d"),
            interval=obb_interval,
            provider=provider,
        )

        df = result.to_df()
        if df.empty:
            raise ValueError(f"OpenBB returned empty DataFrame for {symbol}")

        # Normalise column names to match the rest of the app (Title Case OHLCV)
        col_map = {
            "open": "Open", "high": "High", "low": "Low",
            "close": "Close", "volume": "Volume",
            "adj_close": "Adj Close",
        }
        df = df.rename(columns={k: v for k, v in col_map.items() if k in df.columns})

        # Ensure index is DatetimeIndex
        if not isinstance(df.index, pd.DatetimeIndex):
            df.index = pd.to_datetime(df.index)

        # Normalise index name to "Datetime" to match the rest of the app
        df.index.name = "Datetime"

        required = {"Open", "High", "Low", "Close", "Volume"}
        missing_cols = required - set(df.columns)
        if missing_cols:
            raise ValueError(f"OpenBB response missing columns: {missing_cols}")

        logger.info("OpenBB data loaded: %d candles for %s", len(df), symbol)
        return df

    def _get_yahoo_historical(self, symbol, days, interval):
        """Get historical data from Yahoo Finance"""
        # Normalize interval aliases
        if interval == '1h':
            interval = '60m'

        # Cap days for intraday intervals to what Yahoo actually keeps (per interval: 1m 7 days, 2-30m ~60, 60m ~2 years).
        # It used to be a flat 7 days for all of them, which cut 1h/5m/15m history far below what the source offers.
        from core.chart_window import YAHOO_MAX_DAYS
        capped_days = days
        max_intraday_days = YAHOO_MAX_DAYS.get(interval)
        override = os.getenv('YAHOO_INTRADAY_MAX_DAYS')          # optional hard ceiling for all intraday intervals
        if max_intraday_days is not None and override:
            try:
                max_intraday_days = min(max_intraday_days, int(override))
            except ValueError:
                pass
        if max_intraday_days is not None and days > max_intraday_days:
            logger.warning(
                "Requested %sd of intraday %s data; capping to %sd because Yahoo Finance limits intraday history",
                days, interval, max_intraday_days,
            )
            capped_days = max_intraday_days

        valid_intervals = ['1m', '2m', '5m', '15m', '30m', '60m', '90m', '1d', '5d', '1wk', '1mo', '3mo']
        if interval not in valid_intervals:
            interval = '1d'

        logger.info(f"Downloading Yahoo Finance data: {symbol}, period={capped_days}d, interval={interval}")
        df = download_with_retry(symbol, period=f"{capped_days}d", interval=interval, progress=False)

        # Drop the extra level when Yahoo returns a MultiIndex (Adj Close level)
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.droplevel(1)

        # If download returned no rows, return an empty OHLCV-shaped DataFrame
        if df.empty:
            # The yfinance library path is the one that gets rate-limited (HTTP 429) and takes every stock/ETF/index/FX chart
            # down with it; Yahoo's plain chart endpoint usually still answers. Try it before giving up.
            from core.yahoo_chart import fetch_chart
            fallback = fetch_chart(symbol, capped_days, interval)
            if not fallback.empty:
                logger.info(f"Yahoo library path was empty for {symbol}; loaded {len(fallback)} bars from the direct chart endpoint")
                return fallback
            empty = pd.DataFrame(columns=['Open', 'High', 'Low', 'Close', 'Volume'])
            empty.index.name = 'Datetime'
            logger.info(f"Yahoo Finance returned empty DataFrame for {symbol}")
            return empty

        # If the index is already a DatetimeIndex, normalize/coerce to datetime64[ns]
        if isinstance(df.index, pd.DatetimeIndex) or pd.api.types.is_datetime64_any_dtype(df.index):
            try:
                df.index = pd.to_datetime(df.index)
            except Exception:
                df.index = pd.to_datetime(df.index.astype(str), errors='coerce')

            df.index.name = 'Datetime'
            logger.info(f"Yahoo Finance historical data loaded: {len(df)} candles for {symbol} (index is DatetimeIndex)")
            return df[['Open', 'High', 'Low', 'Close', 'Volume']]

        # Otherwise, reset index and attempt to locate a datetime-like column
        df = df.reset_index()

        datetime_col = None

        # Prefer columns with explicit datetime dtype
        for col in df.columns:
            if pd.api.types.is_datetime64_any_dtype(df[col].dtype):
                datetime_col = col
                break

        # Next, look for likely name matches
        if datetime_col is None:
            for col in df.columns:
                if 'date' in str(col).lower() or 'time' in str(col).lower():
                    datetime_col = col
                    break

        # Try parsing the first column as a last resort
        if datetime_col is None and len(df.columns) > 0:
            first_col = df.columns[0]
            parsed = pd.to_datetime(df[first_col], errors='coerce')
            if not parsed.isna().all():
                datetime_col = first_col

        if datetime_col is None:
            raise KeyError(
                f"Could not determine a datetime column in Yahoo download for {symbol}. "
                f"Columns: {list(df.columns)}. Provide a column named like 'Date'/'Datetime' or ensure the first column is parseable as datetime."
            )

        # Coerce to datetime and drop NA datetimes
        df['Datetime'] = pd.to_datetime(df[datetime_col], errors='coerce')
        before = len(df)
        df = df.dropna(subset=['Datetime'])
        dropped = before - len(df)
        if dropped:
            logger.info(f"Dropped {dropped} rows with non-parseable Datetime for {symbol}")

        if df.empty:
            empty = pd.DataFrame(columns=['Open', 'High', 'Low', 'Close', 'Volume'])
            empty.index.name = 'Datetime'
            logger.info(f"All rows dropped after parsing Datetime for {symbol}; returning empty DataFrame")
            return empty

        df.set_index('Datetime', inplace=True)
        df.index.name = 'Datetime'
        logger.info(f"Yahoo Finance historical data loaded: {len(df)} candles for {symbol} (datetime column: {datetime_col})")
        return df[['Open', 'High', 'Low', 'Close', 'Volume']]

    def _get_recent_data(self, symbol, days, interval='1d'):
        """
        Get recent data. Previously '_get_live_data'.
        Uses historical data for the last few days to simulate 'live' chart.
        """
        # For live display, we use recent historical data
        # Real-time updates come through WebSocket separately
        logger.info("Fetching recent data for display...")
        return self._get_historical_data(symbol, min(days, 7), interval)  # Limit to 7 days for performance

    # REAL-TIME STREAMING METHODS
    def start_realtime_stream(self, symbol, callback):
        """Start real-time WebSocket stream for crypto.

        Public signature is unchanged — callers (ui/main_window.py etc.) are
        unaffected.  If a stream is already active (or mid-reconnect) it is
        cleanly stopped before the new one begins.
        """
        if self._stream_active:
            self.stop_realtime_stream()

        self.active_symbol = symbol
        self._callback = callback
        self._stop_event.clear()   # reset any lingering stop signal

        logger.info(f"[DataLoader] Starting real-time WebSocket for {symbol}")

        # Use Binance WebSocket (no API keys needed for public streams)
        self._start_binance_websocket(symbol)

    def _start_binance_websocket(self, symbol):
        """Start Binance WebSocket with automatic reconnect and heartbeat.

        Reconnect strategy
        ------------------
        * On ``on_close`` or ``on_error`` the reconnect loop (inside
          ``ws_thread``) waits ``_reconnect_delay`` seconds then opens a fresh
          connection.  The delay doubles on each attempt (exponential backoff)
          up to ``_ws_reconnect_max``.  A successful ``on_open`` + first
          message resets the delay to ``_ws_reconnect_initial``.

        Heartbeat liveness check
        ------------------------
        A separate ``_heartbeat_thread`` wakes every ``_ws_heartbeat_interval``
        seconds.  If ``ws_connected`` is True but the last message arrived more
        than ``_ws_heartbeat_staleness`` seconds ago it calls ``ws.close()``
        which unblocks ``run_forever()``, triggering the reconnect loop.

        Both loops honour ``_stop_event`` so ``stop_realtime_stream()``
        terminates everything promptly with no orphaned threads.
        """
        # ------------------------------------------------------------------ #
        #  Tunables (read once at start so tests can override per-instance)   #
        # ------------------------------------------------------------------ #
        _RECONNECT_INITIAL   = self._ws_reconnect_initial
        _RECONNECT_MAX       = self._ws_reconnect_max
        _HEARTBEAT_INTERVAL  = self._ws_heartbeat_interval
        _HEARTBEAT_STALENESS = self._ws_heartbeat_staleness
        _CONNECT_TIMEOUT     = self._ws_connect_timeout

        # Partial-book stream: every message is a best-first snapshot of the top 5
        # levels, so bids[0]/asks[0] really are the best bid/ask. The previous
        # "@depth@100ms" diff stream only lists levels that *changed* in the last
        # 100 ms, which are often far from the touch -- the derived mid-price was
        # off by 1-9% (e.g. 74,230 shown while BTC traded at 81,200).
        stream_name = f"{symbol.lower()}@depth5@100ms"
        ws_url = f"wss://stream.binance.com:9443/ws/{stream_name}"

        # Reset per-stream state
        self._reconnect_delay = _RECONNECT_INITIAL
        self._last_message_time = time.time()
        self._stream_active = True

        # ------------------------------------------------------------------ #
        #  WebSocket callbacks                                                 #
        # ------------------------------------------------------------------ #
        def on_message(ws, message):
            try:
                self._last_message_time = time.time()
                self._reconnect_delay = _RECONNECT_INITIAL  # reset backoff on success
                data = json.loads(message)
                # logger.debug(f"[WebSocket Raw] {message}") # Debug raw message

                # Order book message. Partial-book payloads use "bids"/"asks";
                # the older diff-depth payloads used "b"/"a" (still accepted).
                bids = data.get('bids', data.get('b'))
                asks = data.get('asks', data.get('a'))
                if bids is not None and asks is not None:
                    event_ms = data.get('E')
                    order_book_update = {
                        'symbol': data.get('s') or symbol.upper(),
                        'bids': bids,   # [[price, quantity], ...] best first
                        'asks': asks,   # [[price, quantity], ...] best first
                        'timestamp': datetime.fromtimestamp(event_ms / 1000) if event_ms else datetime.now(),
                        'exchange': 'binance',
                        'type': 'depthUpdate'
                    }
                    self.realtime_queue.put(order_book_update)
                    if self._callback:
                        self._callback(order_book_update)
                # Add handling for other message types if necessary
                else:
                    logger.warning(f"Unhandled WebSocket message type: {data.get('e', 'unknown_event')}")
            except Exception as e:
                logger.error(f"WebSocket message parsing error: {e}, Message: {message}")

        def on_error(ws, error):
            logger.error(f"WebSocket error: {error}")
            self.ws_connected = False

        def on_close(ws, close_status_code, close_msg):
            logger.info(f"WebSocket connection closed for {self.active_symbol}")
            self.ws_connected = False

        def on_open(ws):
            logger.info(f"WebSocket connected for {self.active_symbol}")
            self.ws_connected = True
            self._last_message_time = time.time()
            self._reconnect_delay = _RECONNECT_INITIAL  # reset backoff on clean open

        def _make_ws():
            return websocket.WebSocketApp(
                ws_url,
                on_message=on_message,
                on_error=on_error,
                on_close=on_close,
                on_open=on_open,
            )

        # ------------------------------------------------------------------ #
        #  Reconnect loop — runs inside ws_thread                             #
        # ------------------------------------------------------------------ #
        def _run_ws_with_reconnect():
            while self._stream_active and not self._stop_event.is_set():
                self.ws = _make_ws()
                try:
                    self.ws.run_forever(ping_interval=30, ping_timeout=10)
                except Exception as e:
                    logger.error(f"WebSocket run error: {e}")

                # Exit immediately if stop was requested
                if not self._stream_active or self._stop_event.is_set():
                    break

                # Exponential backoff before next attempt
                delay = self._reconnect_delay
                self._reconnect_delay = min(self._reconnect_delay * 2, _RECONNECT_MAX)
                logger.info(
                    f"[DataLoader] WebSocket for {symbol} disconnected; "
                    f"reconnecting in {delay:.2f}s (backoff)"
                )
                # Block for `delay` seconds, but wake immediately on stop signal
                self._stop_event.wait(timeout=delay)

        # ------------------------------------------------------------------ #
        #  Heartbeat liveness monitor — runs in _heartbeat_thread             #
        # ------------------------------------------------------------------ #
        def _heartbeat_loop():
            # wait() returns True as soon as _stop_event is set, False on timeout
            while not self._stop_event.wait(timeout=_HEARTBEAT_INTERVAL):
                if not self._stream_active:
                    break
                if self.ws_connected and self._last_message_time is not None:
                    staleness = time.time() - self._last_message_time
                    if staleness > _HEARTBEAT_STALENESS:
                        logger.warning(
                            f"[DataLoader] No WS message for {staleness:.0f}s "
                            f"on {symbol}; forcing reconnect"
                        )
                        ws = self.ws
                        if ws:
                            try:
                                ws.close()
                            except Exception:
                                pass
                        # ws_thread's reconnect loop handles the new connection

        # ------------------------------------------------------------------ #
        #  Launch threads                                                      #
        # ------------------------------------------------------------------ #
        self.ws_thread = threading.Thread(target=_run_ws_with_reconnect, daemon=True)
        self.ws_thread.start()

        self._heartbeat_thread = threading.Thread(target=_heartbeat_loop, daemon=True)
        self._heartbeat_thread.start()

        # Wait for the initial connection (not needed for subsequent reconnects)
        start_time = time.time()
        while not self.ws_connected and time.time() - start_time < _CONNECT_TIMEOUT:
            time.sleep(0.1)

        if not self.ws_connected:
            raise Exception(
                f"Failed to establish WebSocket connection for {symbol} "
                f"within {_CONNECT_TIMEOUT} seconds"
            )

    def stop_realtime_stream(self):
        """Stop the real-time WebSocket stream.

        Sets the stop flag and wakes any sleeping reconnect/heartbeat loops,
        then closes the current WebSocket and joins both threads.  No orphaned
        threads remain after this call returns.
        """
        logger.info(f"[DataLoader] Stopping real-time stream for {self.active_symbol}")

        # Signal all loops to exit before doing anything else
        self._stream_active = False
        self._stop_event.set()   # wake sleeping wait() calls immediately

        # Close the WebSocket to unblock run_forever()
        ws = self.ws
        if ws:
            try:
                ws.close()
            except Exception as e:
                logger.error(f"Error closing WebSocket: {e}")
        self.ws = None

        # Join WebSocket (reconnect) thread
        if self.ws_thread:
            self.ws_thread.join(timeout=5)
            if self.ws_thread.is_alive():
                logger.warning("WebSocket thread did not terminate gracefully.")
            self.ws_thread = None

        # Join heartbeat thread
        if self._heartbeat_thread:
            self._heartbeat_thread.join(timeout=2)
            if self._heartbeat_thread.is_alive():
                logger.warning("Heartbeat thread did not terminate gracefully.")
            self._heartbeat_thread = None

        self.ws_connected = False
        self.active_symbol = None
        self._callback = None

        # Clear the queue
        while not self.realtime_queue.empty():
            try:
                self.realtime_queue.get_nowait()
            except Exception:
                break

    def get_realtime_updates(self):
        """Get all available real-time updates from the queue"""
        updates = []
        while not self.realtime_queue.empty():
            try:
                updates.append(self.realtime_queue.get_nowait())
            except:
                break
        return updates

    def get_connection_status(self):
        """Check WebSocket connection status"""
        return {
            'connected': self.ws_connected,
            'active_symbol': self.active_symbol,
            'queue_size': self.realtime_queue.qsize(),
            'thread_alive': self.ws_thread.is_alive() if self.ws_thread else False
        }

    def get_latest_price(self, symbol: str) -> float:
        """Return the most recent price for *symbol* as a float.

        Resolution order:
        1. Live websocket queue — if a stream is active and has order-book data
           for this symbol, derive the mid-price from the best bid/ask.
        2. Recent OHLCV via load_data() (last 2 days, 1-minute candles) —
           returns the last close price without triggering news merging.
        3. Binance CCXT spot ticker — direct fetch_ticker call on the public
           connector (no API keys required).

        Raises ValueError if all three sources fail.
        """
        # 1. Check live WebSocket queue for this symbol
        if self.ws_connected and self.active_symbol and self.active_symbol.upper() == symbol.upper():
            updates = self.get_realtime_updates()
            for update in reversed(updates):
                bids = update.get('bids', [])
                asks = update.get('asks', [])
                if bids and asks:
                    try:
                        best_bid = float(bids[0][0])
                        best_ask = float(asks[0][0])
                        if best_bid > 0 and best_ask > 0:
                            mid_price = (best_bid + best_ask) / 2.0
                            logger.debug(f"get_latest_price({symbol}): websocket mid-price = {mid_price}")
                            return mid_price
                    except (IndexError, ValueError, TypeError):
                        pass

        # 2. Fetch recent OHLCV and return last close (bypass news pipeline)
        try:
            is_crypto = "USDT" in symbol.upper()
            if is_crypto:
                df = self._get_binance_historical(symbol, days=2, interval='1m')
            else:
                try:
                    df = self._get_openbb_historical(symbol, days=2, interval='1m')
                except Exception:
                    df = self._get_yahoo_historical(symbol, days=2, interval='1m')

            if df is not None and not df.empty:
                close_col = 'Close' if 'Close' in df.columns else 'close'
                price = float(df[close_col].iloc[-1])
                logger.debug(f"get_latest_price({symbol}): OHLCV last close = {price}")
                return price
        except Exception as e:
            logger.debug(f"get_latest_price({symbol}): OHLCV fetch failed: {e}")

        # 3. Binance CCXT spot ticker (no keys needed)
        try:
            ccxt_symbol = symbol if '/' in symbol else symbol.replace('USDT', '/USDT')
            ticker = self.binance_public.fetch_ticker(ccxt_symbol)
            price = ticker.get('last') or ticker.get('close')
            if price is not None:
                price = float(price)
                logger.debug(f"get_latest_price({symbol}): Binance ticker = {price}")
                return price
        except Exception as e:
            logger.debug(f"get_latest_price({symbol}): Binance ticker failed: {e}")

        raise ValueError(f"get_latest_price({symbol}): all price sources failed")

    def test_binance_connection(self):
        """Test if Binance API is reachable"""
        try:
            self.binance_public.fetch_time()
            return True
        except Exception as e:
            logger.error(f"Binance connection test failed: {e}")
            return False

    def get_earnings_calendar(self, symbol: str) -> list:
        """Fetch upcoming/past earnings dates for an equity symbol.

        BACKUP NOTE: originally planned via OpenBB's obb.equity.calendar.earnings(),
        but that endpoint only supports provider='fmp', and FMP restricts it to
        legacy accounts with subscriptions predating 2025-08-31 -- a fresh free-tier
        key gets UnauthorizedError regardless of a valid API key. Every OpenBB->FMP
        equity endpoint tested (profile, quote, metrics, income, balance, ratios,
        historical price, estimates) hits the same "Legacy Endpoint" restriction --
        it's not specific to earnings, OpenBB's FMP provider calls FMP's old
        /api/v3//v4/ paths, and a post-2025-08-31 free key only has access to FMP's
        newer /stable/ API surface, which OpenBB's provider integration doesn't use
        at all. Confirmed live: calling https://financialmodelingprep.com/stable/...
        directly with the same key works fine (verified: profile, quote,
        income-statement, ratios, earnings-calendar all return real HTTP 200 data).

        So this bypasses OpenBB's FMP provider and calls FMP's stable REST API
        directly. Two more free-tier constraints worth knowing:
        - The stable earnings-calendar endpoint's `symbol` query param requires a
          paid plan (confirmed: 402 Payment Required). Only the *unfiltered*,
          date-range-only bulk endpoint is free -- so this fetches the bulk list
          and filters for `symbol` client-side in Python.
        - The bulk endpoint only returns companies with an earnings date already
          scheduled in that window (confirmed: ~70 rows across ALL companies for
          a 4-month window) -- a symbol with no result isn't necessarily an error,
          it may just not have a confirmed date yet.

        FMP is tried first (has revenue_estimate/revenue_actual, which yfinance's
        earnings_dates does not carry). Falls back to yfinance's Ticker.earnings_dates
        if FMP_API_KEY isn't configured, the request fails, or no row matches the
        symbol in the fetched window.

        Returns a list of dicts: [{"date": "YYYY-MM-DD", "eps_estimate": float|None,
        "eps_actual": float|None, "revenue_estimate": float|None, "revenue_actual": float|None}, ...]
        Returns [] for crypto symbols (no earnings) and on any fetch failure —
        never raises, matching the graceful-degradation pattern used throughout
        this class.
        """
        is_crypto = "USDT" in symbol.upper()
        if is_crypto:
            logger.debug("get_earnings_calendar(%s): crypto symbol, no earnings data", symbol)
            return []

        fmp_results = self._get_earnings_calendar_fmp(symbol)
        if fmp_results:
            return fmp_results

        return self._get_earnings_calendar_yfinance(symbol)

    def _get_earnings_calendar_fmp(self, symbol: str) -> list:
        """FMP stable-API earnings calendar (has revenue estimate/actual). See
        get_earnings_calendar()'s docstring for why this calls FMP's REST API
        directly instead of going through OpenBB. Returns [] on any failure
        (missing key, network error, no matching row) so the caller can fall
        back to yfinance -- never raises.
        """
        api_key = os.getenv("OPENBB_FMP_API_KEY", "").strip()
        if not api_key:
            return []

        try:
            # Free tier also rejects date ranges beyond roughly a ~120-day
            # total window with 402 Payment Required, separately from the
            # `symbol` param restriction above (confirmed live: 30d back +
            # 90d fwd = 200 OK, 90d back + 90d fwd = 402). Kept comfortably
            # inside that boundary rather than right at the edge.
            start = (datetime.now() - timedelta(days=30)).strftime("%Y-%m-%d")
            end = (datetime.now() + timedelta(days=90)).strftime("%Y-%m-%d")
            resp = requests.get(
                "https://financialmodelingprep.com/stable/earnings-calendar",
                params={"from": start, "to": end, "apikey": api_key},
                timeout=15,
            )
            resp.raise_for_status()
            rows = resp.json()
            if not isinstance(rows, list):
                logger.warning("get_earnings_calendar(%s): unexpected FMP response shape: %s", symbol, type(rows))
                return []

            matches = [row for row in rows if row.get("symbol") == symbol]
            results = [
                {
                    "date": row.get("date"),
                    "eps_estimate": _to_float_or_none(row.get("epsEstimated")),
                    "eps_actual": _to_float_or_none(row.get("epsActual")),
                    "revenue_estimate": _to_float_or_none(row.get("revenueEstimated")),
                    "revenue_actual": _to_float_or_none(row.get("revenueActual")),
                }
                for row in matches
            ]
            if results:
                logger.info("get_earnings_calendar(%s): %d entries via FMP", symbol, len(results))
            return results

        except Exception as e:
            logger.warning("get_earnings_calendar(%s) FMP fetch failed, will try yfinance: %s", symbol, e)
            return []

    # ------------------------------------------------------------------
    # Phase 4.2: Options chain + Greeks retrieval via IBKR (read-only)
    # ------------------------------------------------------------------

    def get_options_chain(
        self,
        symbol: str,
        expiry=None,
        strikes_near_spot: int = 10,
        broker_manager=None,
    ) -> "pd.DataFrame":
        """Fetch an options chain for *symbol* from IBKR (read-only market data).

        Requires an IBKR connector to be connected via *broker_manager*.  When
        IBKR is unavailable the method returns an empty DataFrame with the correct
        column schema (zero rows) and logs the reason — it never raises into the UI
        and never fabricates data.

        Parameters
        ----------
        symbol : str
            Underlying ticker (equity / ETF), e.g. ``"AAPL"``.
        expiry : str, datetime.date, or None
            Target expiry (YYYYMMDD or YYYY-MM-DD).  Defaults to the nearest
            listed expiry when ``None``.
        strikes_near_spot : int
            Number of strikes above and below spot to include.  Default 10.
        broker_manager : BrokerManager or None
            Configured BrokerManager instance.  Must have an active IBKR broker
            (``broker_manager.brokers['IBKR'] is not None``) for data to be
            returned.

        Returns
        -------
        pd.DataFrame
            See ``core.options_chain.get_options_chain`` for the full column
            schema.  Returns an empty DataFrame (zero rows, correct columns) when
            IBKR is unavailable.
        """
        from core.options_chain import CHAIN_COLUMNS, get_options_chain as _fetch

        def _empty(reason: str) -> pd.DataFrame:
            logger.warning("DataLoader.get_options_chain: %s", reason)
            return pd.DataFrame(columns=CHAIN_COLUMNS)

        if broker_manager is None:
            return _empty("no broker_manager supplied")

        ibkr_connector = broker_manager.brokers.get("IBKR")
        if ibkr_connector is None:
            return _empty("IBKR connector not configured (set IBKR_ENABLED=1)")

        ib = getattr(ibkr_connector, "ib", None)
        if ib is None:
            return _empty("IBKRConnector has no .ib attribute")

        return _fetch(
            ib,
            symbol=symbol,
            expiry=expiry,
            strikes_near_spot=strikes_near_spot,
        )

    def _get_earnings_calendar_yfinance(self, symbol: str) -> list:
        """Fallback path: yfinance's Ticker.earnings_dates. No revenue figures
        available from this source (see get_earnings_calendar()'s docstring)."""
        try:
            df = fetch_earnings_dates_with_retry(symbol)
            if df is None or df.empty:
                return []

            results = []
            for idx, row in df.iterrows():
                results.append({
                    "date": idx.strftime("%Y-%m-%d") if hasattr(idx, "strftime") else str(idx),
                    "eps_estimate": _to_float_or_none(row.get("EPS Estimate")),
                    "eps_actual": _to_float_or_none(row.get("Reported EPS")),
                    "revenue_estimate": None,   # yfinance's earnings_dates doesn't carry revenue figures
                    "revenue_actual": None,
                })
            logger.info("get_earnings_calendar(%s): %d entries via yfinance", symbol, len(results))
            return results

        except Exception as e:
            logger.warning("get_earnings_calendar(%s) yfinance fetch failed: %s", symbol, e)
            return []