"""Dash "Live Chart (beta)" tab (T11 slice S2b): page address, asset loading, and the vendored library's licence files."""
import os
import re
from urllib.parse import parse_qs, urlsplit

import pytest

pytest.importorskip("dash")

from dash_app import live_chart as lc

ASSETS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "dash_app", "assets")


def test_chart_src_escapes_symbols_and_sizes_history():
    q = parse_qs(urlsplit(lc.chart_src("/assets/chart/index.html", "^GSPC", "1h", 9001)).query)
    assert q == {"symbol": ["^GSPC"], "interval": ["1h"], "days": ["125.0"], "port": ["9001"]}
    assert "EURUSD%3DX" in lc.chart_src("/x", "EURUSD=X", "1d", 1)


def test_history_days():
    assert lc.history_days("BTCUSDT", "1m") == 1.0 and lc.history_days("BTCUSDT", "1h") == 25.0
    assert lc.history_days("AAPL", "1m") == 5.0           # long enough to reach back over a long weekend
    assert lc.history_days("AAPL", "1d") == 400.0


def test_ensure_hub_starts_once_and_attaches_when_another_app_owns_it(monkeypatch):
    from core.market_data import hub
    calls = []

    class Owned:
        port = 9100

    answers = [("ws://127.0.0.1:9100", None), ("ws://127.0.0.1:9100", Owned())]
    monkeypatch.setattr(hub, "start_or_attach", lambda: calls.append(1) or answers.pop(0))
    monkeypatch.setattr(lc, "_hub", None)
    assert lc.ensure_hub() == 9100                         # attached to another app's hub: asked again next time
    assert lc.ensure_hub() == 9100 and lc.ensure_hub() == 9100
    assert len(calls) == 2


def test_app_serves_the_page_without_loading_its_scripts_into_the_main_page():
    from dash_app.app import app
    client = app.server.test_client()
    main = client.get("/").get_data(as_text=True)
    assert "chart/chart.js" not in main and "lightweight-charts" not in main and "theme.css" in main
    page = client.get("/assets/chart/index.html").get_data(as_text=True)
    for src in re.findall(r'<script src="([^"]+)"', page):
        assert client.get("/assets/chart/" + src).status_code == 200, src


def test_tab_is_in_the_trade_workspace_and_wired():
    from core import ui_options
    from dash_app.app import app
    from dash_app.layout import build_layout
    assert "live-chart-frame" in str(build_layout())
    assert ui_options.workspace_for("Live Chart (beta)") == "Trade" and "Live Chart (beta)" in ui_options.TAB_WORKSPACE
    assert "live-chart-frame.src" in app.callback_map


def test_licence_condition_attribution_and_notice_are_kept():
    vendor = os.path.join(ASSETS, "chart", "vendor")
    assert {"LICENSE", "NOTICE"} <= set(os.listdir(vendor))
    with open(os.path.join(ASSETS, "chart", "chart.js"), encoding="utf-8") as f:
        assert "attributionLogo: true" in f.read()
