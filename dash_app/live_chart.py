"""Dash "Live Chart (beta)" tab (board T11, slice S2b): the shared chart page in a frame, fed by the local market data hub.

The Plotly chart stays the default. This tab follows the Symbol and Interval of the top bar. The page and its vendored
chart library live in dash_app/assets/chart/; candles move over a websocket, so Dash itself does no work per tick.
"""
from __future__ import annotations

import threading
from typing import Optional
from urllib.parse import urlencode, urlsplit

from dash import Input, Output, dcc, html
from dash.exceptions import PreventUpdate

from core.chart_builder import THEME
from core.instruments import kind_of
from core.logger import logger
from core.market_data.aggregator import parse_interval

TAB_VALUE = "live-chart-tab"
# Dash loads every .js file under assets/ into the main page; these belong to the framed page only (they are still served).
ASSETS_IGNORE = r"^(chart|lightweight-charts\..*)\.js$"
TARGET_BARS = 600
_hub = None
_hub_lock = threading.Lock()


def ensure_hub() -> int:
    """Start the hub in this process, or attach to the one another app already runs. Returns its port."""
    global _hub
    from core.market_data.hub import start_or_attach
    with _hub_lock:
        if _hub is not None:
            return _hub.port
        url, _hub = start_or_attach()
        return int(urlsplit(url).port)


def history_days(symbol: str, interval: str) -> float:
    """Days to load for about TARGET_BARS bars. Markets that close need more calendar days, and at least a long weekend."""
    days = TARGET_BARS * parse_interval(interval) / 86400.0
    return round(min(400.0, max(1.0, days) if kind_of(symbol) == "crypto" else max(5.0, days * 5)), 2)


def chart_src(base: str, symbol: str, interval: str, port: int) -> str:
    return base + "?" + urlencode({"symbol": symbol, "interval": interval, "days": history_days(symbol, interval), "port": port})


def live_chart_tab(tab_style: dict, selected_style: dict) -> dcc.Tab:
    return dcc.Tab(label="Live Chart (beta)", value=TAB_VALUE, style=tab_style, selected_style=selected_style, children=[
        html.Iframe(id="live-chart-frame", title="Live chart",
                    style={"width": "100%", "height": "480px", "border": f"1px solid {THEME['border']}", "marginTop": "8px"}),
        html.Div("Follows the Symbol and Interval above. Live candles are built from polled prices: every 2 s for crypto, "
                 "every 10 s for the rest, so fast wicks can be missed and the newest bars have no volume.",
                 style={"color": THEME["text_muted"], "fontSize": "11px", "margin": "4px 0"}),
    ])


def register_live_chart_callbacks(app) -> None:
    from dash_app.callbacks import _resolve_symbol

    @app.callback(
        Output("live-chart-frame", "src"),
        Input("bottom-tabs", "value"),
        Input("symbol-dropdown", "value"),
        Input("custom-symbol-input", "value"),
        Input("interval-dropdown", "value"),
    )
    def update_live_chart(tab: Optional[str], selected: Optional[str], custom: Optional[str], interval: Optional[str]) -> str:
        symbol = _resolve_symbol(custom, selected)
        if tab != TAB_VALUE or not symbol or not interval:
            raise PreventUpdate
        try:
            port = ensure_hub()
        except Exception:  # noqa: BLE001 -- the page itself reports "Disconnected"; the rest of the app must keep working
            logger.exception("live chart: the market data hub did not start")
            port = 8765
        return chart_src(app.get_asset_url("chart/index.html"), symbol, interval, port)
