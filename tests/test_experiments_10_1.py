"""Phase 10.1 slice 2 runner: one run only, JSON-safe output. Synthetic data, no network."""
import json

import numpy as np
import pandas as pd

import core.kyle_lambda as kl
import training_ground.experiments_10_1 as ex
from tests.test_kyle_lambda import panel_for


def _raw(n=5):
    idx = pd.date_range("2024-01-01", periods=n, freq="h")
    return pd.DataFrame({"Open": 1.0, "Close": 2.0, "QuoteVolume": 10.0, "TakerBuyQuote": 4.0}, index=idx)


def test_load_bars_reports_missing_bars(monkeypatch):
    monkeypatch.setattr(ex, "fetch_klines_range", lambda *a, **k: _raw().drop(pd.Timestamp("2024-01-01 02:00")))
    bars, rep = ex.load_bars(["A"], pd.Timestamp("2024-01-01"), pd.Timestamp("2024-01-01 04:00"))
    assert list(bars["A"].columns) == ["close", "quote_volume", "taker_buy_quote"]
    assert rep["A"]["bars"] == 4 and rep["A"]["missing"] == 1 and rep["A"]["taker_share_outside_0_1"] == 0


def test_run_refuses_when_a_result_exists(tmp_path, monkeypatch):
    path = tmp_path / "r.json"
    path.write_text("{}")
    monkeypatch.setattr(ex, "RESULT_PATH", str(path))
    monkeypatch.setattr(ex, "load_bars", lambda *a, **k: (_ for _ in ()).throw(AssertionError("must not download")))
    assert ex.main([]) == 2 and path.read_text() == "{}"


def test_payload_is_strict_json_and_has_the_secondary_intervals():
    panel, counts = panel_for([5, 6, 7], pi=1.0, hours=1500)
    res = kl.run(panel, n_boot=60, min_coins=3, min_bars=300, counts=counts)
    lo, hi = res.secondary["theta_ci"]
    assert lo < hi and set(res.secondary["lambda_i_shrunk_ci"]) == {"C0", "C1", "C2"}
    out = json.loads(json.dumps(ex.to_payload(res, {}), allow_nan=False))
    assert out["verdict"] == res.verdict and len(out["pi_ci"]) == 2


def test_plain_turns_nan_into_none():
    assert ex._plain({"a": np.array([1.0, np.nan]), "b": np.bool_(True)}) == {"a": [1.0, None], "b": True}
