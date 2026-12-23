"""Desktop chart: DataLoadWorker results/errors and the temp-file render (BOARD I10).

The chart is written to a file and opened with ``load()`` because ``QWebEngineView.setHtml()`` silently shows a blank
page above ~2 MB, and the page embeds plotly.js (more than that on its own). These tests cover the file, a real page
load, and the worker's success, failure and "already loading" paths. The successful end-to-end load is in test_gui.py.

Runs offscreen without network; skipped where PyQt5 is not installed (the CI runner).
"""
import os
import tempfile
import threading
import time
from unittest.mock import MagicMock

import pandas as pd
import pytest

pytest.importorskip("PyQt5.QtWebEngineWidgets")

SET_HTML_LIMIT = 2 * 1024 * 1024


@pytest.fixture
def window(request, qapp, tmp_path, monkeypatch):
    """A MainWindow whose timers never fire (no automatic load, news or quote fetch) and whose temp dir is private.
    Its web views are plain widgets that record calls, unless the test asks for ``real_web_view``: browser views of
    earlier windows outlive destroy() and slowed the one real page load from about 6 s to 27 s."""
    import ui.main_window as mw
    from PyQt5.QtWidgets import QWidget
    from ui import research_lab_panel

    class RecordingView(QWidget):
        def __init__(self, *a):
            super().__init__(*a)
            self.load, self.setHtml = MagicMock(), MagicMock()

    if getattr(request, "param", None) != "real_web_view":
        monkeypatch.setattr(mw, "QWebEngineView", RecordingView)
        monkeypatch.setattr(research_lab_panel, "QWebEngineView", RecordingView)

    class InertTimer(mw.QTimer):
        singleShot = staticmethod(lambda *a, **k: None)

        def start(self, *a):
            pass

    monkeypatch.setattr(mw, "QTimer", InertTimer)
    monkeypatch.setattr(tempfile, "gettempdir", lambda: str(tmp_path))
    strategies = MagicMock()
    strategies.get_available_strategies.return_value = ["EMA Crossover"]
    win = mw.MainWindow(data_loader=MagicMock(), strategy_manager=strategies, broker_manager=MagicMock(), missing_deps=[])
    yield win
    worker = getattr(win, "_data_load_worker", None)
    if worker is not None:
        worker.wait(5000)
    win.destroy()


def _frame(n=60, close=100.0):
    idx = pd.date_range("2026-01-01", periods=n, freq="D")
    return pd.DataFrame({"Open": close, "High": close + 1, "Low": close - 1, "Close": close, "Volume": 1000.0}, index=idx)


def _wait(qapp, condition, seconds):
    deadline = time.monotonic() + seconds
    while not condition() and time.monotonic() < deadline:
        qapp.processEvents()
        time.sleep(0.01)
    return condition()


def _worker(load_data):
    from ui.main_window import DataLoadWorker
    loader = MagicMock()
    loader.load_data.side_effect = load_data
    w = DataLoadWorker(loader, "BTCUSDT", "Historical", False, 30, "1d")
    results, errors = [], []
    w.results_ready.connect(results.append)
    w.error.connect(errors.append)
    return w, loader, results, errors


def test_worker_passes_the_request_on_and_emits_the_frame(qapp):
    df = _frame()
    w, loader, results, errors = _worker(lambda **kw: df)
    w.run()                                              # called directly: no thread needed for the contract
    loader.load_data.assert_called_once_with(symbol="BTCUSDT", source="Historical", live=False, days=30, interval="1d")
    assert len(results) == 1 and results[0] is df and errors == []


def test_worker_reports_a_loader_failure_instead_of_raising(qapp):
    def fail(**kw):
        raise RuntimeError("source down")
    w, _, results, errors = _worker(fail)
    w.run()
    assert results == [] and errors == ["source down"]


def test_failed_load_shows_the_error_and_keeps_the_old_chart(qapp, window):
    window.df = old = _frame()
    window.data_loader.load_data.side_effect = RuntimeError("source down")
    window.load_data()
    assert _wait(qapp, lambda: window.statusBar().currentMessage().startswith("Error"), 5)
    assert "source down" in window.statusBar().currentMessage() and window.df is old


def test_second_load_while_one_is_running_is_refused(qapp, window):
    release = threading.Event()
    window.data_loader.load_data.side_effect = lambda **kw: (release.wait(5), _frame())[1]
    window.load_data()
    first = window._data_load_worker
    try:
        window.load_data()
        assert window._data_load_worker is first
        assert "Already loading" in window.statusBar().currentMessage()
    finally:
        release.set()
    assert _wait(qapp, lambda: window.statusBar().currentMessage().startswith("Loaded"), 5)
    assert window.data_loader.load_data.call_count == 1


def test_empty_result_is_an_error_and_draws_nothing(window, tmp_path):
    window._on_data_loaded(_frame().iloc[:0], "BTCUSDT")
    assert "empty" in window.statusBar().currentMessage()
    assert not (tmp_path / "algotrader_chart.html").exists()


def test_chart_is_loaded_from_a_file_and_each_redraw_replaces_it(window, tmp_path):
    view = window.plotly_view
    view.setHtml.reset_mock()                            # the small start page is allowed to use setHtml
    chart = tmp_path / "algotrader_chart.html"
    pages = []
    for title in ("first-chart", "second-chart"):
        window.df = _frame()
        window.plot_candles()
        window.fig.update_layout(title=title)
        window.update_plotly_view()
        pages.append(chart.read_text(encoding="utf-8"))
    assert "first-chart" in pages[0]
    assert "second-chart" in pages[1] and "first-chart" not in pages[1]
    assert {c.args[0].toLocalFile() for c in view.load.call_args_list} == {str(chart)}
    view.setHtml.assert_not_called()


@pytest.mark.parametrize("window", ["real_web_view"], indirect=True)
def test_a_page_above_the_sethtml_limit_really_renders(qapp, window, tmp_path):
    loaded, answers = [], []
    chart = str(tmp_path / "algotrader_chart.html")
    view = window.plotly_view
    view.loadFinished.connect(lambda ok: loaded.append((view.url().toLocalFile(), ok)))   # also fires for the start page
    window._on_data_loaded(_frame(), "BTCUSDT")
    assert window.statusBar().currentMessage().startswith("Loaded 60 candles")
    assert os.path.getsize(chart) > SET_HTML_LIMIT
    assert _wait(qapp, lambda: (chart, True) in loaded, 30), f"chart page not loaded: {loaded}"

    view.page().runJavaScript(                           # ask the page itself for the candles plotly holds
        "(function(){var g=document.querySelector('.js-plotly-plot');"
        "return g && g.data ? g.data[0].type + ':' + g.data[0].x.length : 'no chart';})()", answers.append)
    assert _wait(qapp, lambda: bool(answers), 10)
    assert answers == ["candlestick:60"]
