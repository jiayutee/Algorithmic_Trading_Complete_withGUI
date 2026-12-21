"""Phase 10.1 slice 1: the Kyle's lambda harness recovers planted parameters and rejects noise. Synthetic data only."""
import numpy as np
import pandas as pd
import pytest

import core.kyle_lambda as kl

START = pd.Timestamp("2024-01-01")
W0 = START + pd.Timedelta(days=30)          # window starts after a 30-day warm-up


def make_bars(lam, pi, theta=0.0, hours=3000, seed=0, V=1e6, sigma=40.0, lag=6):
    """Hourly klines with a planted impact: r_t = lam*x_t - (1-pi)*lam*x_{t-lag} + theta*dD_t + noise (x in %).

    The reversal comes ``lag`` bars later (inside the 24 h window). With lag=1 the pooled bounce term dD partly
    absorbs the reversal (dD_t contains -D_{t-1}), which biases lambda down: see test_one_bar_reversal_note.
    """
    rng = np.random.default_rng(seed)
    n = hours + 720
    qv = V * np.exp(rng.normal(0, 0.1, n))
    x = np.clip(rng.normal(0, 0.08, n), -0.5, 0.5)          # net flow / normal hourly turnover
    net = x * V
    x_pct = 100 * net / (V * np.exp(0.1 ** 2 / 2))           # what the estimator sees (mean of qv)
    D = np.sign(net)
    dD = np.r_[0.0, np.diff(D)]
    prev = np.r_[np.zeros(lag), x_pct[:-lag]]
    r = lam * x_pct - (1 - pi) * lam * prev + theta * dD + rng.normal(0, sigma, n)
    close = 100 * np.exp(np.cumsum(r) / 1e4)
    idx = pd.date_range(START, periods=n, freq="h")
    return pd.DataFrame({"close": close, "quote_volume": qv, "taker_buy_quote": (qv + net) / 2}, index=idx)


def window(hours=3000):
    end = W0 + pd.Timedelta(hours=hours - 1)
    split = W0 + pd.Timedelta(hours=int(hours * 0.6))
    return dict(window_start=W0, window_end=end, split=split)


def panel_for(lams, pi, theta=0.0, hours=3000, seed=0):
    bars = {f"C{i}": make_bars(l, pi, theta, hours, seed + i) for i, l in enumerate(lams)}
    return kl.build_panel(bars, **window(hours))


# ------------------------------------------------------------------ construction

def test_flow_normaliser_uses_only_past_bars():
    b = make_bars(5, 1, hours=200)
    rows, _ = kl.coin_rows(b, **window(200))
    t = rows.index[50]
    b2 = b.copy()
    b2.loc[t:, "quote_volume"] *= 10                      # change the bar itself and everything after
    b2.loc[t:, "taker_buy_quote"] = b2.loc[t:, "quote_volume"] / 2
    rows2, _ = kl.coin_rows(b2, **window(200))
    # the normaliser at t must not move (x at t changes only through t's own net flow)
    assert rows.loc[t, "norm"] == pytest.approx(rows2.loc[t, "norm"])


def test_boundary_rows_and_zero_volume_are_dropped_and_counted():
    b = make_bars(5, 1, hours=500)
    w = window(500)
    b.loc[W0 + pd.Timedelta(hours=10), "quote_volume"] = 0.0
    rows, c = kl.coin_rows(b, **w)
    assert c["zero_volume"] == 1
    assert c["fit_boundary"] == 24                       # last 24 fit bars: forward sum would cross the split
    assert c["holdout_end"] == 24                        # last 24 window bars: forward sum would run past the end
    fit = rows[rows["set"] == "fit"]
    assert (fit.index + pd.Timedelta(hours=24) < w["split"]).all()
    assert (rows.index <= w["window_end"] - pd.Timedelta(hours=24)).all()
    assert rows[["r", "x", "dD", "cr"]].notna().all().all()


def test_warmup_bars_are_never_regression_rows():
    b = make_bars(5, 1, hours=300)
    rows, _ = kl.coin_rows(b, **window(300))
    assert rows.index.min() >= W0


def test_missing_columns_raise():
    with pytest.raises(ValueError):
        kl.coin_rows(pd.DataFrame({"close": [1.0]}, index=[W0]))


# ------------------------------------------------------------------ shrinkage

def test_dl_no_between_coin_spread_pools_fully():
    out = kl.dersimonian_laird(np.array([2.0, 2.0, 2.0]), np.array([0.5, 1.0, 2.0]))
    assert out["tau2"] == 0.0
    assert out["mu"] == pytest.approx(2.0)
    assert np.allclose(out["w"], 0.0)


def test_dl_noisy_coins_are_shrunk_more():
    est = np.array([1.0, 5.0, 9.0, 20.0])
    se = np.array([0.1, 0.1, 0.1, 5.0])
    out = kl.dersimonian_laird(est, se)
    assert out["tau2"] > 0
    assert out["w"][3] < out["w"][0]
    assert abs(out["shrunk"][3] - out["mu"]) < abs(est[3] - out["mu"])


# ------------------------------------------------------------------ recovery

def test_recovers_planted_lambda_i_theta_and_pi_permanent():
    lams = [3.0, 5.0, 8.0, 12.0]
    panel, counts = panel_for(lams, pi=1.0, theta=6.0)
    res = kl.run(panel, n_boot=200, min_coins=4, min_bars=1000, counts=counts)
    h = res.holdout
    assert np.allclose(h["lambda_i_raw"], lams, atol=0.6)
    assert h["theta"] == pytest.approx(6.0, abs=2.0)
    assert h["pi"] == pytest.approx(1.0, abs=0.25)
    assert res.verdict == kl.VERDICT_PERMANENT
    assert res.lambda_ci[0] > 0
    assert "MOSTLY PERMANENT" in res.verdict_line()


def test_recovers_pi_zero_transitory():
    # The 25-bar sum also carries the impact of the other 24 bars' flow, so lambda24 is noisy: 8 coins, 4,000 h.
    # Recovery is checked without dD in the 24 h fit (see test_bounce_control_biases_pi_down for the approved setting).
    panel, _ = panel_for([4.0, 6.0, 8.0, 10.0] * 2, pi=0.0, hours=4000, seed=10)
    res = kl.run(panel, n_boot=200, min_coins=8, min_bars=1500, bounce_in_24h=False)
    assert res.holdout["pi"] == pytest.approx(0.0, abs=0.25)
    assert res.verdict == kl.VERDICT_TRANSITORY
    assert kl.run(panel, n_boot=200, min_coins=8, min_bars=1500).verdict == kl.VERDICT_TRANSITORY


@pytest.mark.parametrize("pi", [0.0, 0.5, 1.0])
def test_bounce_control_biases_pi_down(pi):
    """Finding behind amendment A1: with dD in the 24 h regression (original setting), pi reads ~0.5*(1-pi) too low
    when earlier flow reverses inside the window; without it (the default since A1) pi is recovered."""
    panel, _ = panel_for([6.0] * 8, pi=pi, hours=6000, seed=3)
    hold = panel[panel["set"] == "holdout"]
    with_dd = kl.estimate(hold, bounce_in_24h=True)["pi"]
    without = kl.estimate(hold)["pi"]                     # default = amendment A1 (no dD in the 24 h fit)
    assert without == pytest.approx(pi, abs=0.1)
    if pi < 1.0:
        assert with_dd < pi - 0.2
    else:
        assert with_dd == pytest.approx(1.0, abs=0.1)


def test_default_follows_amendment_a1_and_reports_original_setting():
    panel, _ = panel_for([6.0] * 8, pi=0.5, hours=4000, seed=3)
    res = kl.run(panel, n_boot=100, min_coins=8, min_bars=1500)
    assert res.holdout["pi"] == pytest.approx(0.5, abs=0.15)
    assert res.secondary["pi_with_bounce_in_24h"] < res.holdout["pi"] - 0.1


def test_one_bar_reversal_note():
    """Documented limit: a reversal one bar later is partly absorbed by dD, so lambda (same bar) comes out low.

    Not a protocol change; reported so the real-data reading knows this shape of reversal is not cleanly separated.
    """
    bars = {f"C{i}": make_bars(8.0, 0.0, hours=3000, seed=50 + i, lag=1) for i in range(4)}
    panel, _ = kl.build_panel(bars, **window(3000))
    h = kl.estimate(panel[panel["set"] == "holdout"])
    assert h["lambda"] < 8.0 - 1.0


def test_omitting_bounce_changes_lambda_when_theta_present():
    panel, _ = panel_for([5.0, 5.0, 5.0, 5.0], pi=1.0, theta=20.0, seed=20)
    res = kl.run(panel, n_boot=50, min_coins=4, min_bars=1000)
    sec = res.secondary
    assert sec["lambda_without_bounce_mean"] > res.holdout["lambda"] + 0.5   # bounce is positively tied to flow sign
    assert np.isfinite(sec["predictive_next_bar_slope"])


def test_fit_set_is_reported_separately():
    panel, _ = panel_for([5.0, 5.0, 5.0, 5.0], pi=1.0, seed=30)
    res = kl.run(panel, n_boot=50, min_coins=4, min_bars=1000)
    assert res.fit is not None and res.fit["lambda"] == pytest.approx(5.0, abs=0.6)


# ------------------------------------------------------------------ sample bar and decision rule

def test_insufficient_data_below_the_sample_bar():
    panel, _ = panel_for([5.0, 5.0, 5.0, 5.0], pi=1.0, hours=1500, seed=40)
    res = kl.run(panel, n_boot=50)                       # defaults: 6 coins x 4,000 holdout bars
    assert res.verdict == kl.VERDICT_INSUFFICIENT
    assert not res.sample_ok


@pytest.mark.parametrize("lam_ci,pi_ci,ok,expected", [
    ([1, 2], [0.6, 0.9], False, kl.VERDICT_INSUFFICIENT),
    ([-0.1, 2], [0.6, 0.9], True, kl.VERDICT_NO_IMPACT),
    ([0.1, 2], [0.51, 0.9], True, kl.VERDICT_PERMANENT),
    ([0.1, 2], [0.1, 0.49], True, kl.VERDICT_TRANSITORY),
    ([0.1, 2], [0.3, 0.7], True, kl.VERDICT_UNDETERMINED),
])
def test_decision_rule(lam_ci, pi_ci, ok, expected):
    assert kl.decide(lam_ci, pi_ci, ok) == expected


def test_frozen_constants_match_preregistration():
    assert kl.SPLIT == pd.Timestamp("2026-02-12") and kl.WINDOW_START == pd.Timestamp("2024-12-01")
    assert kl.WINDOW_END == pd.Timestamp("2026-11-30 23:00") and kl.WARMUP_START == pd.Timestamp("2024-11-01")
    assert (kl.N_BOOT, kl.SEED, kl.MIN_COINS, kl.MIN_HOLDOUT_BARS, kl.HORIZON) == (2000, 101, 6, 4000, 24)
    assert len(kl.COINS) == 8 and kl.PI_THRESHOLD == 0.5


# ------------------------------------------------------------------ noise: false-positive rate of the gate

def _noise_panel(rng, coins=4, hours=600, h=24):
    parts = []
    t = pd.date_range("2025-01-01", periods=hours, freq="h")
    for c in range(coins):
        r = rng.normal(0, 40, hours + h + 1)
        x = rng.normal(0, 0.08, hours + h + 1)
        D = np.sign(x)
        dD = np.r_[0.0, np.diff(D)]
        cr = pd.Series(r[::-1]).rolling(h + 1).sum().to_numpy()[::-1]
        parts.append(pd.DataFrame({"coin": f"C{c}", "time": t, "r": r[:hours], "x": x[:hours], "dD": dD[:hours],
                                   "cr": cr[:hours], "set": "holdout", "norm": 1e6, "r_next": r[1:hours + 1]}))
    return pd.concat(parts, ignore_index=True)


def test_noise_rarely_passes_the_impact_gate():
    rng = np.random.default_rng(7)
    sims = 60
    passed = 0
    for _ in range(sims):
        res = kl.run(_noise_panel(rng), n_boot=199, min_coins=4, min_bars=500)
        assert res.verdict in (kl.VERDICT_NO_IMPACT, kl.VERDICT_UNDETERMINED,
                               kl.VERDICT_PERMANENT, kl.VERDICT_TRANSITORY)
        passed += res.verdict != kl.VERDICT_NO_IMPACT
    # one-sided 2.5% nominal; a 25-block bootstrap under-covers a little, so allow up to 15%
    assert passed / sims <= 0.15
