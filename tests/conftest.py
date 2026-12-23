"""Fixtures for the desktop (PyQt5) tests under tests/. They run offscreen; files that need Qt skip themselves without it."""
import os

import pytest


@pytest.fixture(scope="session")
def qapp():
    """The one QApplication, kept for the whole session: a second one created after the first is gone makes the next
    QWebEngineView crash the interpreter, so a per-file fixture breaks as soon as two files use it."""
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    if hasattr(os, "geteuid") and os.geteuid() == 0:
        os.environ.setdefault("QTWEBENGINE_DISABLE_SANDBOX", "1")   # as root (containers) Chromium aborts otherwise
    from PyQt5 import QtWebEngineWidgets  # noqa: F401  (must be imported before QApplication)
    from PyQt5.QtWidgets import QApplication
    app = QApplication.instance() or QApplication([])
    yield app
