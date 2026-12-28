# Unified market data and live charting — plan and status

Plan written 2026-12-08 (Phase 0); status last updated **2026-12-28**. Board row: T11. Owner OK 2026-12-08: build it, free data only.

## Status at a glance (2026-12-28)
| Step | What | State |
|---|---|---|
| S1 | `core/market_data`: fallback chains, circuit breaker, any-interval bars, Binance + Binance mirror + Yahoo | **Merged** (PR #64, 2026-12-08). Live-checked on the Mac 2026-12-08: 6/6 symbols, 4/4 quotes, 0.2–0.8 s each |
| S2a | Local stream hub `ws://127.0.0.1:8765` (`core/market_data/hub.py`), first app owns it, others attach | **Merged** (PR #70, 2026-12-28) |
| S2b-1 | Shared lightweight-charts page, Dash "Live Chart (beta)" tab, market-hours status and UTC times (section 6, items 1–2) | **In review** (branch `team/T11-20261228`) |
| S2b-2 | Desktop view of the same page behind a setting | **Next** after S2b-1 merges |
| S3–S7 | See section 4 | Not started |

Owner ask (2026-12-08): replace the laggy, not-live price charts with one market data provider that covers stocks, crypto,
forex, futures and options, with fallbacks if one source fails, plus charting, custom scripts, backtesting and paper/live
execution. Live trading stays disabled behind `brokers/execution_guard.py` throughout.

## 1. Why the charts are slow and not live (audit of the current code)

| # | Finding | Where |
|---|---|---|
| A1 | Desktop redraws the **whole Plotly figure** into a temp HTML file with plotly.js embedded (~3.5 MB) and reloads the web view on each update. That is the lag. | `ui/main_window.py` `update_plotly_view()` |
| A2 | Desktop live candles are built from the **order-book mid-price** (`depth5`), not trades, and have no volume. Real candles and the live bar disagree. | `process_realtime_data()`, `core/data_loader.py` `_start_binance_websocket` |
| A3 | Dash polls every 1.5 s and only moves a "live tick" dot; the last candle itself never updates. Stocks are polled every ~10.5 s from Yahoo. | `dash_app/callbacks.py` `update_live_price` |
| A4 | Only Binance crypto has a stream. Stocks, ETFs, FX, futures have no live source (Yahoo REST, often 429 rate-limited; OpenBB equity broken upstream, board I7). | `core/data_loader.py`, `core/yahoo_chart.py` |
| A5 | **Four separate price paths** for the same symbol: chart (DataLoader → kline cache / Yahoo / OpenBB), live tick (WS mid), watchlist (Binance 24h REST / Yahoo daily close), paper marking (own fetch). They show different numbers, which is the P&L/data inconsistency from design review #3. | `core/watchlist.py`, `core/paper_marking.py`, `core/live_price_service.py` |
| A6 | One `DataLoader` (and one WebSocket) per subscribed symbol; no shared hub between desktop and Dash. | `core/live_price_service.py` |
| A7 | Good parts to keep: SQLite kline cache with paging (`core/kline_cache.py`), chart windowing/LOD (`core/chart_window.py`), WS reconnect + heartbeat, news-source circuit breaker pattern (`core/news_health.py`), instrument catalogue (`core/instruments.py`), options chain via IBKR (`core/options_chain.py`). | |

## 2. The named repos, checked (2026-12-08)

Licence and release data from npm/PyPI registries and the GitHub pages. "Fit" = for this Python + PyQt5 + Dash project.

| Named | What it actually is | Licence | Activity | Fit | Verdict |
|---|---|---|---|---|---|
| lightweight charts | TradingView `lightweight-charts` 5.3.0 (JS, canvas, tiny) | Apache-2.0, **attribution required** (keep its logo link/NOTICE) | v5.3.0 2026-11-10 | Excellent: one HTML page works in QWebEngineView and Dash; `series.update()` = true live candles | **Primary chart engine** |
| tradex | `tradex-chart` 0.158 (JS web component, indicators, drawing). Not the same as `saifullahshafin/open-source-tradingview`, which calls itself TradeX (row below) | **GPL-3.0** | last npm 2025-10 | Good features, but GPL would bind our code | Reference only |
| opercharts | `dylanpersonguy/OpenCharts` (link from owner): React 19 + Vite app on lightweight-charts 4, CCXT/Alpaca adapters, Pine transpiler, paper engine | MIT | 479 stars, 19 commits, early stage; bundled Binance data + simulated live feed, synthetic order book | Different stack (React SPA); validates the lightweight-charts choice | Ideas only |
| wickline | `keptaduona/wickline` (link from owner): Electron desktop app on lightweight-charts; live crypto/stocks/ETF/FX/futures, 100 indicators, option chains + greeks, JS scripts in a sandboxed Web Worker, backtests, paper trading | MIT | 463 stars, 128 commits, pre-1.0 (0.1.x) | Closest match to the ask and the same chart engine we picked. Data mostly from unofficial endpoints (Yahoo, Nasdaq, exchange APIs). Unsigned binaries; README tells users to strip macOS quarantine (`xattr -cr`), so don't install the binary, read the source | **Best reference.** MIT lets us borrow code with notice (e.g. Greeks, indicator maths, worker sandbox pattern) |
| tickview | No such repo found. Closest: `@dmidz/tickschart` (small hobby lib) | - | - | - | Skip |
| degenview | `degenview/degenview` (link from owner): Rust desktop app (macOS/Win/Linux): crypto incl. perps, US stocks (Yahoo, Alpaca opt.), FX via Oanda, Polymarket/Kalshi; 18 chart types, 80+ drawings, local Pine v6 with debugger, paper trading, alerts, local MCP server | **GPL-3.0** | 315 stars, 3,767 commits, tagged releases, Homebrew cask; most mature of the four | Rust + GPL: can't embed in our Python code without GPL-ing it. Fine to **run side by side** as a standalone charting app | Use standalone if wanted; don't integrate |
| openpinescript | `be-thomas/OpenPineScript`: Pine v1–v6 → JS transpiler, ~4,400 tests, single author, no PRs | **GPL-3.0** | active, 97 stars | Would bind our code; JS not Python | Optional external tool only |
| (owner link) open-source-tradingview | `saifullahshafin/open-source-tradingview` (self-named "TradeX"): Python local server + browser app, three engines (Vela, lightweight-charts, KLineChart Pro), Pine editor, order-flow (footprint, TPO), optional MT5 | **AGPL-3.0** (+ bundled AGPL PineTS) | 160 stars, 35 commits, early (Pine conversions unverified) | Same Python+browser shape as ours, but AGPL; install is an unpinned `curl \| sh` / `irm \| iex` that also fetches MT5 and asks for MT5 credentials | Reference only; don't run its installer |
| (alt.) PyneCore | Python Pine-like runtime, `pynesys-pynecore` 6.16 | Apache-2.0 | 2026-12-07 | Python, same language as our backend | **Candidate for Pine-style scripts** (slice S6) |
| (alt.) PineTS | Pine-like JS runtime (LuxAlgo) | **AGPL-3.0** | 2026-10 | Licence too strong | Skip |
| quantconnectlean | QuantConnect LEAN engine (C# + Python algos, Docker CLI) | Apache-2.0 | very active, ~23k stars | Huge, .NET + Docker, own data format; duplicates backtrader + NautilusTrader | Reference only |
| stocksharp | StockSharp (C#: API, Designer, Hydra, Terminal, many connectors) | Apache-2.0 API (check per component) | ~11k stars | .NET/Windows-centric; owner is on macOS + Python | Reference only |
| (alt.) KLineChart | `klinecharts` 10.1 (JS, built-in indicators + drawing tools, zero deps) | Apache-2.0 | 2026-11-16 | Same embedding as lightweight-charts | **Backup chart engine** |
| (alt.) ccxt | Unified API for ~100 exchanges, REST + WebSocket (pro is now in the free package) | MIT | 4.5.96, 2026-12-04, already in requirements | Crypto fallbacks with no keys | **Crypto fallback providers** |

### 2a. Licence decision (owner, 2026-12-08): the app stays private
So GPL/AGPL code may be used where it is better than ours; every such component is listed in `THIRD_PARTY_LICENSES.md`
(obligations if the app is ever sold or shared). Re-weighed:
- **Pine scripts:** OpenPineScript (GPL, Pine v1–v6, ~4,400 tests) is now the **first choice for Pine compatibility**, run
  in the chart page (it emits JS) or in a Node subprocess; PyneCore (Apache-2.0, Python) stays the option for running Pine-style
  strategies inside Python backtests. S6 compares both on a few real scripts; PineTS (AGPL) only if both fall short.
- **Order-flow views** (footprint, TPO, volume profile): open-source-tradingview (AGPL, Python) is a code reference for S4,
  next to our `core/order_flow_data.py`. Its installer is still not to be run.
- **Unchanged:** lightweight-charts primary and KLineChart backup (both better maintained than TradeX-chart, whose last
  release is 2025-10); DegenView stays standalone (Rust app, nothing to import into Python); Wickline (MIT) stays the main
  code reference.

## 3. Proposed architecture (adapted to this repo, no new framework)

```
core/market_data/                    # new package (MEDIUM tier)
  models.py      Bar, Quote, Trade dataclasses: symbol, ts (UTC), source, delayed: bool, age_s
  provider.py    MarketDataProvider protocol: capabilities(asset_kind), get_bars(), stream(), health()
  registry.py    ordered fallback chain per asset kind + per-provider circuit breaker (news_health pattern)
  aggregator.py  trades -> OHLCV bars for any interval incl. custom (2m, 45m, 3h); one implementation for all
  store.py       extends kline_cache SQLite to any provider (bars keyed by symbol/interval/source)
  hub.py         one local stream hub: ws://127.0.0.1:<port>, normalized JSON bars/quotes; first app to start owns it
  providers/     binance.py (existing WS/REST), ccxt_crypto.py, yahoo.py, alpaca.py*, finnhub.py*, ibkr.py*  (*opt-in keys)
dash_app/assets/chart/               # LOW tier
  index.html + chart.js              one chart page; vendored lightweight-charts.standalone (+ LICENSE/NOTICE)
                                     KLineChart as backup engine, Plotly path kept as last resort
```

- **Both front ends load the same chart page.** Desktop: `QWebEngineView` loads it once (no more temp-file reloads).
  Dash: an iframe/tab. The page subscribes to the hub and calls `series.update()` per tick: live candles, no redraw.
- **One price per symbol.** Chart, watchlist, order preview and paper marking all read the hub, so the numbers agree
  (fixes A5). Every price carries `source`, `age_s` and `delayed`; the UI shows a badge (Live / Delayed / Stale / Fallback: X).
- **Fallback chain per asset class** (registry switches on error, timeout or stale data, then retries the primary):

| Asset | Primary | Fallback 1 | Fallback 2 | Notes |
|---|---|---|---|---|
| Crypto | Binance WS trades + klines (no key) | ccxt: Bybit / OKX / Coinbase / Kraken WS | Binance REST poll, then Yahoo `-USD` | true live |
| US stocks / ETFs | Alpaca IEX WS (free key) | Finnhub WS trades (free key) | Yahoo chart API poll | IEX ≈ a few % of volume; free tiers to be verified in S3 |
| Indices | Yahoo (`^GSPC` …) | Alpha Vantage (key) | cache | mostly delayed |
| FX | Finnhub WS (free key) | Yahoo `=X` poll | Alpha Vantage | |
| Futures | IBKR (opt-in, needs paid data) | Yahoo `=F` (delayed 10–30 min) | cache | badge says Delayed |
| Options | IBKR chain + model greeks (exists) | yfinance chain + local Black-Scholes greeks | cache | |

Without any keys you still get live crypto and delayed stocks/FX/futures; keys only add sources.
- **Charting features:** Candles/Heikin-Ashi/line/area, volume pane, indicators computed server-side with the existing
  `core/ta_engine.py` (so backtests and charts use the same maths), drawings saved per symbol in SQLite. Multi-pane layouts later.
- **Custom scripts:** Python indicator files (`def compute(df) -> Series/DataFrame`) run in a subprocess with a timeout and
  plotted on the chart. Pine-style scripts via PyneCore as an optional add-on, after a short evaluation. No GPL/AGPL code is bundled.
- **Backtesting:** keep backtrader (and NautilusTrader in the 3.11 env); feed it from the same store so "what you see is
  what you test". LEAN/StockSharp not adopted.
- **Paper/live execution:** keep `SimulatedBroker` + `core/execution/`; later add order lines on the chart that call the same
  paper order path. Live adapters stay behind the execution guard and **off** (`LIVE_TRADING_ENABLED` unset).

## 4. Slices (one PR each; risk tier from `scripts/pr_risk.py`)

| Slice | What | Tier | Owner merges? |
|---|---|---|---|
| S1 | `core/market_data` models, provider protocol, registry with fallback + health, aggregator, Binance + Yahoo providers wrapping existing code; unit tests with fakes. No UI change. | MEDIUM | yes |
| S2a | Stream hub (PR #70): history + live bars/quotes over a localhost websocket | MEDIUM | yes |
| S2b | Shared chart page with vendored lightweight-charts (attribution kept, row in `THIRD_PARTY_LICENSES.md`); Dash "Live Chart (beta)" tab and desktop view behind a setting, Plotly stays default; must include improvements 1–2 in section 6 | MEDIUM (core) + LOW (UI) | yes |
| S3 | ccxt crypto fallbacks, Alpaca/Finnhub stock + FX (keys optional); watchlist, order preview and paper marking read the hub | MEDIUM | yes |
| S4 | Indicators via ta_engine, KLineChart backup engine, drawings persistence, Heikin-Ashi, custom intervals | MEDIUM/LOW | yes |
| S5 | Options chain fallback (yfinance + Black-Scholes greeks), futures via IBKR opt-in | MEDIUM | yes |
| S6 | Python custom-indicator scripts (sandboxed); PyneCore evaluation note | MEDIUM | yes |
| S7 | On-chart paper orders (draggable lines) through the existing paper path; Risk Officer review | HIGH | yes |
| — | Make the new chart the default and retire the temp-file Plotly path | owner decision after S2–S4 | |

New dependency: none for S1–S2 (`ccxt`, `websockets` are already in `requirements.txt`); lightweight-charts is a vendored
JS file. `alpaca-py`/`finnhub-python` (Apache-2.0) only if you want those keys in S3 (requirements changes are HIGH tier).

## 5. Limits and open questions for the owner

1. Truly live stock/futures data is not free. **Answered 2026-12-08: free data only** (owner rule: no paid feeds or usage-billed APIs
   without explicit consent). Free paths: Alpaca IEX (partial volume, free key), Finnhub free WS (free key), Yahoo (delayed/rate-limited).
2. Cloud reach: the Default cloud environment allows `data-api.binance.vision` (the S1 `binance_vision` fallback); `api.binance.com`
   returns 451 and Yahoo is blocked from the cloud. Yahoo/stock live checks therefore run on the Mac; cloud tests use fakes.
3. Owner sent links 2026-12-08 for degenview, wickline, opercharts (= OpenCharts) and open-source-tradingview; all four reviewed above. They don't change the plan: the two most complete ones (Wickline, MIT; DegenView, GPL) confirm the lightweight-charts + multi-source design. Wickline is the code reference for S4–S6. "tickview" is still not found.
4. Make the new chart the default only after you have used it (S2–S4).

## 6. Improvements found so far (to fold into the next slices)
From the S1 live check, the PR #70 review and the audit. Numbers 1–2 are required for S2b; the rest are tagged with their slice.
1. **Market-hours status (S2b).** A 2-hour-old AAPL or gold quote after the close is correct, not stale, but must show
   "Market closed", not "Live". Add a session check per asset kind (crypto 24/7; US equities by exchange hours and holidays;
   FX Sun 22:00–Fri 22:00 UTC; futures by contract session) and send `market_open` with every quote.
2. **One time zone (S2b).** Yahoo bars are exchange-local and the hub reads them as UTC (flagged `index_tz`). Convert to UTC inside
   `core/market_data` (Yahoo returns `gmtoffset`), so the chart never shifts stock or FX candles by hours.
3. **Real live candles (S3, first item).** PR #70 builds live bars from a quote polled every 2 s: no volume, highs/lows can be missed.
   Feed the aggregator from trade streams instead (Binance `@trade`/`@aggTrade`; the mirror host serves the same data), keeping
   the 2 s poll as the fallback.
4. **One price path (S3).** Move the watchlist (`core/watchlist.py`), order preview and paper marking (`core/paper_marking.py`) onto
   the hub, then retire `core/live_price_service.py` (one WebSocket per symbol). This is what removes the P&L/price disagreement.
5. **Partial-bar flag (S2b/S3).** The last bar can still be forming (e.g. EURUSD 1h, O=H=L=C, volume 0). Mark it `forming` so
   charts draw it differently and backtests never use it.
6. **Health on screen (S3).** Show `MarketData.status()` (which source is up, cool-downs) in both apps, next to the price badge.
7. **Cloud-testable fixtures (S3).** Record a small real-data fixture (Binance mirror + one Yahoo response, taken on the Mac) so
   cloud CI can test parsing against real payloads, not only fakes.
8. **Free keys only (S3).** Alpaca IEX and Finnhub stay opt-in with free-tier keys; nothing that bills per use.

## 7. Will the overnight team pick this up?
Yes, through BOARD row T11: the work session takes `ready`/`review` rows each night. S2b-1 (with improvements 1–2) is in review;
after it merges the Engineer's next item is S2b-2 (desktop view), then S3 (3, 4, 6, 7, 8). Anything MEDIUM or HIGH still waits
for the owner to merge.

Sources: [lightweight-charts](https://github.com/tradingview/lightweight-charts), [TradeX-chart](https://github.com/tradex-app/TradeX-chart),
[OpenCharts](https://github.com/dylanpersonguy/OpenCharts), [Wickline](https://github.com/keptaduona/wickline), [DegenView](https://github.com/degenview/degenview), [open-source-tradingview](https://github.com/saifullahshafin/open-source-tradingview),
[OpenPineScript](https://github.com/be-thomas/OpenPineScript), [PyneCore](https://pypi.org/project/pynesys-pynecore/),
[PineTS](https://github.com/QuantForgeOrg/PineTS), [LEAN](https://github.com/QuantConnect/Lean), [StockSharp](https://github.com/StockSharp/StockSharp),
[KLineChart](https://github.com/klinecharts/KLineChart), [ccxt](https://github.com/ccxt/ccxt); npm/PyPI registry metadata 2026-12-08.
