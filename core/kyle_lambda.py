"""Phase 10.1 (BOARD T2): Kyle's lambda harness -- how much does order flow move crypto prices, and does it stay?

Implements the frozen protocol in ``docs/PHASE_10_1_PREREGISTRATION.md`` (approved 2026-12-13). Slice 1 = this
module + ``tests/test_kyle_lambda.py`` on SYNTHETIC data only. No network, no real data, no order path.

Model (per coin i, hourly bar t):

    r_{i,t} = a_i + lambda_i * x_{i,t} + theta * dD_{i,t} + e_{i,t}

* ``r``      log close-to-close return in basis points.
* ``x``      net taker-buy quote volume / mean hourly quote volume of the 720 bars BEFORE t (past data only).
             The regression uses ``x`` in PERCENT (``x_pct = 100 * x``), so lambda is "bp per 1% of normal hourly turnover".
* ``dD``     change of D = sign(net flow): the transitory (bid-ask bounce) term, theta pooled across coins.
* lambda24   same regression with y = r_t + ... + r_{t+24} (25 bars); ``pi = lambda24 / lambda`` (population, shrunk).
* lambda_i   shrunk to the precision-weighted mean with DerSimonian-Laird (tau^2 from the data, no hand-set penalty).
* Intervals  day-block bootstrap resampling whole UTC days for ALL coins together, 2,000 draws, seed 101:
             1-day blocks for lambda (and the gate), 2-day blocks for lambda24 and pi.

Implementation choices the pre-registration leaves open (stated here, fixed before any real-data run):
* Standard errors fed to DerSimonian-Laird are classical OLS errors (one pooled residual variance). They only set the
  shrinkage weights; every reported interval comes from the bootstrap, which does not assume them.
* The bootstrap works on per-block sufficient statistics (X'X, X'y, y'y), so a draw is a weighted sum, not a refit.
* All coins with usable rows enter the stacked regression; the 4,000-bar rule only decides INSUFFICIENT DATA.
* FINDING (slice 1, synthetic data, before any real-data run): with the protocol's "same controls" the 24 h
  regression also contains dD_t, and that biases pi DOWN whenever earlier flow reverses inside the 24 h window.
  dD_t = D_t - D_{t-1} carries -D_{t-1}; the 25-bar sum contains the reversal of bar t-1's impact, so the dD coefficient
  picks that reversal up, and because dD_t also moves with x_t, part of it is credited to x_t. Planted pi = 0 / 0.5 / 1
  reads about -0.5 / 0.25 / 1.0 with dD in the 24 h fit, and about 0.0 / 0.5 / 1.0 without it. Amendment A1
  (owner, 2026-12-21) therefore drops dD from the 24 h regression: ``bounce_in_24h=False`` is the confirmatory
  default; True (the original setting) is reported only as a descriptive comparison.
* Known limit found on synthetic data: a reversal that comes ONE bar later is partly absorbed by the pooled dD term
  (dD_t contains -D_{t-1}), so same-bar lambda reads low in that case. Reversals two or more bars later are separated.
* A block (day or 2-day) is counted from the first holdout UTC midnight; all coins share the same blocks.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Optional

import numpy as np
import pandas as pd

# --- Frozen protocol constants (PHASE_10_1_PREREGISTRATION.md) --------------------------------------------------
WARMUP_START = pd.Timestamp("2024-11-01 00:00")
WINDOW_START = pd.Timestamp("2024-12-01 00:00")
WINDOW_END = pd.Timestamp("2026-11-30 23:00")      # open time of the last bar in the window
SPLIT = pd.Timestamp("2026-02-12 00:00")           # first holdout bar opens here
HORIZON = 24                                       # forward sum covers bars t .. t+24 (25 bars)
NORM_BARS = 720                                    # 30 days of hourly bars
MIN_HISTORY = 600                                  # of the 720 bars before t
MIN_COINS = 6
MIN_HOLDOUT_BARS = 4000
N_BOOT = 2000
SEED = 101
PI_THRESHOLD = 0.5
COINS = ("BTCUSDT", "ETHUSDT", "BNBUSDT", "XRPUSDT", "ADAUSDT", "LTCUSDT", "LINKUSDT", "TRXUSDT")

VERDICT_INSUFFICIENT = "INSUFFICIENT DATA"
VERDICT_NO_IMPACT = "NO MEASURABLE IMPACT"
VERDICT_PERMANENT = "MOSTLY PERMANENT"
VERDICT_TRANSITORY = "MOSTLY TRANSITORY"
VERDICT_UNDETERMINED = "UNDETERMINED"


# --- 1. Panel construction ----------------------------------------------------------------------------------------

def coin_rows(bars: pd.DataFrame, *, window_start=WINDOW_START, window_end=WINDOW_END, split=SPLIT,
              horizon: int = HORIZON) -> tuple[pd.DataFrame, Dict[str, int]]:
    """Turn one coin's hourly klines into regression rows.

    ``bars``: index = bar open time (UTC-naive, hourly), columns ``close``, ``quote_volume``, ``taker_buy_quote``.
    Must start at the warm-up (30 days before ``window_start``). Returns (rows, drop counts). Rows carry
    ``r, x, dD, cr, set`` where set is ``fit`` or ``holdout``; every row has all four numbers (same rows for
    lambda and lambda24).
    """
    need = {"close", "quote_volume", "taker_buy_quote"}
    missing = need - set(bars.columns)
    if missing:
        raise ValueError(f"bars missing columns: {sorted(missing)}")
    b = bars.sort_index()
    b = b[~b.index.duplicated(keep="first")]
    grid = pd.date_range(b.index.min().floor("h"), max(b.index.max(), window_end), freq="h")
    b = b.reindex(grid)

    qv = b["quote_volume"].astype(float)
    zero = qv.notna() & (qv <= 0)
    qv_ok = qv.where(~zero)                                      # zero-volume bars are dropped
    close = b["close"].astype(float).where(~zero)
    net = 2.0 * b["taker_buy_quote"].astype(float) - qv_ok

    # Past-only normaliser: the 720 bars BEFORE t (shift 1); history rule = >= 600 usable of those 720.
    past = qv_ok.shift(1).rolling(NORM_BARS, min_periods=1)
    norm = past.mean()
    hist = past.count()
    x = net / norm
    D = np.sign(net)
    dD = D - D.shift(1)
    r = 1e4 * np.log(close / close.shift(1))
    # cr_t = r_t + ... + r_{t+h}; NaN if any bar in the span is missing.
    cr = r[::-1].rolling(horizon + 1, min_periods=horizon + 1).sum()[::-1]

    df = pd.DataFrame({"r": r, "x": x, "dD": dD, "cr": cr, "hist": hist, "zero": zero})
    t = df.index
    in_window = (t >= window_start) & (t <= window_end)
    df = df[in_window]
    t = df.index
    span_end = t + pd.Timedelta(hours=horizon)
    is_fit = t < split
    keep_fit = is_fit & (span_end < split)
    keep_hold = (~is_fit) & (span_end <= window_end)

    counts = {
        "window_bars": int(len(df)),
        "zero_volume": int(df["zero"].sum()),
        "short_history": int(((df["hist"] < MIN_HISTORY) & ~df["zero"]).sum()),
        "fit_boundary": int((is_fit & ~keep_fit).sum()),
        "holdout_end": int(((~is_fit) & ~keep_hold).sum()),
    }
    ok = (~df["zero"]) & (df["hist"] >= MIN_HISTORY) & (keep_fit | keep_hold)
    ok &= df[["r", "x", "dD", "cr"]].notna().all(axis=1)
    counts["missing_values"] = int(len(df) - ok.sum()) - counts["zero_volume"] - counts["short_history"] \
        - counts["fit_boundary"] - counts["holdout_end"]
    counts["missing_values"] = max(counts["missing_values"], 0)
    out = df.loc[ok, ["r", "x", "dD", "cr"]].copy()
    out["set"] = np.where(out.index < split, "fit", "holdout")
    out["norm"] = norm.reindex(out.index)
    out["r_next"] = r.shift(-1).reindex(out.index)
    counts["rows_fit"] = int((out["set"] == "fit").sum())
    counts["rows_holdout"] = int((out["set"] == "holdout").sum())
    return out, counts


def build_panel(bars_by_coin: Dict[str, pd.DataFrame], **kw) -> tuple[pd.DataFrame, Dict[str, Dict[str, int]]]:
    """Stack every coin's rows into one long panel (columns coin, time, r, x, dD, cr, set, norm, r_next)."""
    parts, counts = [], {}
    for coin, bars in bars_by_coin.items():
        rows, c = coin_rows(bars, **kw)
        rows = rows.rename_axis("time").reset_index()
        rows.insert(0, "coin", coin)
        parts.append(rows)
        counts[coin] = c
    panel = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
    return panel, counts


# --- 2. Stacked regression on sufficient statistics --------------------------------------------------------------

def _design(panel: pd.DataFrame, coins: list[str], with_bounce: bool = True, x_col: str = "x") -> np.ndarray:
    """Columns: C coin intercepts, C coin slopes on x_pct, then (optionally) one pooled dD column."""
    n, C = len(panel), len(coins)
    idx = pd.Categorical(panel["coin"], categories=coins).codes
    X = np.zeros((n, 2 * C + (1 if with_bounce else 0)))
    X[np.arange(n), idx] = 1.0
    X[np.arange(n), C + idx] = 100.0 * panel[x_col].to_numpy(float)
    if with_bounce:
        X[:, 2 * C] = panel["dD"].to_numpy(float)
    return X


@dataclass
class Stats:
    """Additive OLS sufficient statistics for one set of rows (and several y's sharing the same X)."""
    xtx: np.ndarray
    xty: np.ndarray        # (k, m)
    yty: np.ndarray        # (m,)
    n: float


def _stats(X: np.ndarray, Y: np.ndarray) -> Stats:
    return Stats(X.T @ X, X.T @ Y, (Y * Y).sum(axis=0), float(len(X)))


def _solve(s: Stats, C: int):
    """OLS coefficients and classical standard errors for every y column. Returns (beta (k,m), se (k,m))."""
    k = s.xtx.shape[0]
    inv = np.linalg.pinv(s.xtx)
    beta = inv @ s.xty
    rss = s.yty - 2 * np.einsum("km,km->m", beta, s.xty) + np.einsum("km,kl,lm->m", beta, s.xtx, beta)
    dof = max(s.n - k, 1.0)
    sigma2 = np.maximum(rss, 0) / dof
    se = np.sqrt(np.outer(np.clip(np.diag(inv), 0, None), sigma2))
    return beta, se


def _solve_both(s: Stats, C: int, bounce_in_24h: bool = False):
    """Same-bar fit always has the dD control. With ``bounce_in_24h=False`` the 25-bar fit drops it (columns 0..2C-1
    of the same sufficient statistics), so no extra pass over the data is needed."""
    beta, se = _solve(s, C)
    if not bounce_in_24h:
        sub = Stats(s.xtx[:2 * C, :2 * C], s.xty[:2 * C, 1:2], s.yty[1:2], s.n)
        b2, s2 = _solve(sub, C)
        beta[:, 1], se[:, 1] = np.nan, np.nan
        beta[:2 * C, 1], se[:2 * C, 1] = b2[:, 0], s2[:, 0]
    return beta, se


def dersimonian_laird(est: np.ndarray, se: np.ndarray) -> dict:
    """Random-effects pooling. Returns mu (population mean), tau2, weights w_i = tau2/(tau2+se_i^2), shrunk values."""
    est, se = np.asarray(est, float), np.asarray(se, float)
    ok = np.isfinite(est) & np.isfinite(se) & (se > 0)
    e, s = est[ok], se[ok]
    k = len(e)
    if k == 0:
        return {"mu": np.nan, "tau2": np.nan, "w": np.full_like(est, np.nan), "shrunk": np.full_like(est, np.nan)}
    v = s ** 2
    w_fe = 1.0 / v
    mu_fe = np.sum(w_fe * e) / np.sum(w_fe)
    if k > 1:
        Q = np.sum(w_fe * (e - mu_fe) ** 2)
        denom = np.sum(w_fe) - np.sum(w_fe ** 2) / np.sum(w_fe)
        tau2 = max(0.0, (Q - (k - 1)) / denom) if denom > 0 else 0.0
    else:
        tau2 = 0.0
    w_re = 1.0 / (v + tau2)
    mu = float(np.sum(w_re * e) / np.sum(w_re))
    w = np.full_like(est, np.nan)
    shrunk = np.full_like(est, np.nan)
    w[ok] = tau2 / (tau2 + v)
    shrunk[ok] = mu + w[ok] * (e - mu)
    return {"mu": mu, "tau2": float(tau2), "w": w, "shrunk": shrunk}


def _summarise(beta: np.ndarray, se: np.ndarray, C: int, with_bounce: bool = True) -> dict:
    """beta/se columns: 0 = same-bar y (r), 1 = 25-bar y (cr). Population values are DL means."""
    dl1 = dersimonian_laird(beta[C:2 * C, 0], se[C:2 * C, 0])
    dl24 = dersimonian_laird(beta[C:2 * C, 1], se[C:2 * C, 1])
    lam, lam24 = dl1["mu"], dl24["mu"]
    pi = lam24 / lam if lam not in (0.0,) and np.isfinite(lam) else np.nan
    out = {"lambda": lam, "lambda24": lam24, "pi": pi, "tau2": dl1["tau2"],
           "lambda_i_raw": beta[C:2 * C, 0], "lambda_i_se": se[C:2 * C, 0],
           "lambda_i_shrunk": dl1["shrunk"], "w_i": dl1["w"],
           "lambda24_i_raw": beta[C:2 * C, 1], "lambda24_i_shrunk": dl24["shrunk"]}
    if with_bounce:
        out["theta"] = float(beta[2 * C, 0])
        out["theta_se"] = float(se[2 * C, 0])
    return out


def estimate(panel: pd.DataFrame, coins: Optional[list] = None, bounce_in_24h: bool = False) -> dict:
    """Point estimates on the given rows (call with the holdout rows, or the fit rows for comparison).

    ``bounce_in_24h=False`` is the confirmatory setting (amendment A1, 2026-12-21: no dD in the 24 h regression).
    True is the original setting, kept only to report the bias described in the module docstring.
    """
    coins = list(coins or sorted(panel["coin"].unique()))
    X = _design(panel, coins)
    Y = panel[["r", "cr"]].to_numpy(float)
    beta, se = _solve_both(_stats(X, Y), len(coins), bounce_in_24h)
    out = _summarise(beta, se, len(coins))
    out["coins"] = coins
    return out


# --- 3. Day-block bootstrap -----------------------------------------------------------------------------------------

def _block_ids(times: pd.Series, block_days: int) -> np.ndarray:
    t = pd.to_datetime(times)
    origin = t.min().normalize()
    return ((t - origin) // pd.Timedelta(days=block_days)).to_numpy(np.int64)


def block_bootstrap(panel: pd.DataFrame, coins: list, block_days: int, n_boot: int = N_BOOT, seed: int = SEED,
                    bounce_in_24h: bool = False) -> dict:
    """Resample whole blocks of UTC days (all coins together). Returns, per draw: lambda, lambda24, pi, theta and the
    shrunk lambda of every coin."""
    C = len(coins)
    X = _design(panel, coins)
    Y = panel[["r", "cr"]].to_numpy(float)
    ids = _block_ids(panel["time"], block_days)
    uniq, inv = np.unique(ids, return_inverse=True)
    B = len(uniq)
    k, m = X.shape[1], Y.shape[1]
    xtx_b = np.zeros((B, k, k))
    xty_b = np.zeros((B, k, m))
    yty_b = np.zeros((B, m))
    n_b = np.bincount(inv, minlength=B).astype(float)
    for b in range(B):
        sel = inv == b
        Xb, Yb = X[sel], Y[sel]
        xtx_b[b] = Xb.T @ Xb
        xty_b[b] = Xb.T @ Yb
        yty_b[b] = (Yb * Yb).sum(axis=0)
    rng = np.random.default_rng(seed)
    lam = np.full(n_boot, np.nan)
    lam24 = np.full(n_boot, np.nan)
    pi = np.full(n_boot, np.nan)
    theta = np.full(n_boot, np.nan)
    shrunk = np.full((n_boot, C), np.nan)
    for d in range(n_boot):
        cnt = np.bincount(rng.integers(0, B, B), minlength=B).astype(float)
        s = Stats(np.tensordot(cnt, xtx_b, 1), np.tensordot(cnt, xty_b, 1), cnt @ yty_b, float(cnt @ n_b))
        beta, se = _solve_both(s, C, bounce_in_24h)
        o = _summarise(beta, se, C, with_bounce=True)
        lam[d], lam24[d], pi[d] = o["lambda"], o["lambda24"], o["pi"]
        theta[d], shrunk[d] = o["theta"], o["lambda_i_shrunk"]
    return {"lambda": lam, "lambda24": lam24, "pi": pi, "theta": theta, "lambda_i_shrunk": shrunk, "blocks": B}


def _ci(a: np.ndarray) -> list:
    a = a[np.isfinite(a)]
    return [float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))] if len(a) else [np.nan, np.nan]


# --- 4. Verdict ------------------------------------------------------------------------------------------------------

def decide(lambda_ci, pi_ci, sample_ok: bool, threshold: float = PI_THRESHOLD) -> str:
    """The pre-registered decision rule, as a pure function."""
    if not sample_ok:
        return VERDICT_INSUFFICIENT
    if not (np.isfinite(lambda_ci[0]) and lambda_ci[0] > 0):
        return VERDICT_NO_IMPACT
    if pi_ci[0] > threshold:
        return VERDICT_PERMANENT
    if pi_ci[1] < threshold:
        return VERDICT_TRANSITORY
    return VERDICT_UNDETERMINED


@dataclass
class Result:
    verdict: str
    sample_ok: bool
    holdout_rows: Dict[str, int]
    holdout: dict
    fit: Optional[dict]
    lambda_ci: list
    lambda24_ci: list
    pi_ci: list
    secondary: dict = field(default_factory=dict)
    counts: dict = field(default_factory=dict)

    def verdict_line(self) -> str:
        h = self.holdout
        return (f"VERDICT: {self.verdict} | lambda={h['lambda']:.3f} bp per 1% "
                f"[{self.lambda_ci[0]:.3f}, {self.lambda_ci[1]:.3f}] | pi={h['pi']:.3f} "
                f"[{self.pi_ci[0]:.3f}, {self.pi_ci[1]:.3f}] | coins with >= {MIN_HOLDOUT_BARS} holdout bars: "
                f"{sum(v >= MIN_HOLDOUT_BARS for v in self.holdout_rows.values())}/{len(self.holdout_rows)}")


def secondary(panel: pd.DataFrame, coins: list, est: dict) -> dict:
    """Descriptive numbers (no pass/fail): bounce effect on lambda, next-bar slope, Spearman vs log volume."""
    C = len(coins)
    Y = panel[["r"]].to_numpy(float)
    b_nb, se_nb = _solve(_stats(_design(panel, coins, with_bounce=False), Y), C)
    dl_nb = dersimonian_laird(b_nb[C:2 * C, 0], se_nb[C:2 * C, 0])
    nxt = panel.dropna(subset=["r_next"])
    b_pr, se_pr = _solve(_stats(_design(nxt, coins), nxt[["r_next"]].to_numpy(float)), C)
    dl_pr = dersimonian_laird(b_pr[C:2 * C, 0], se_pr[C:2 * C, 0])
    logv = np.log(panel.groupby("coin")["norm"].mean().reindex(coins).to_numpy(float))
    lam_s = np.asarray(est["lambda_i_shrunk"], float)
    ok = np.isfinite(logv) & np.isfinite(lam_s)
    a, b = pd.Series(lam_s[ok]).rank(), pd.Series(logv[ok]).rank()
    rho = float(a.corr(b)) if ok.sum() > 2 and a.nunique() > 1 and b.nunique() > 1 else np.nan
    return {"lambda_without_bounce_mean": float(dl_nb["mu"]),
            "predictive_next_bar_slope": float(dl_pr["mu"]),
            "spearman_lambda_vs_log_volume": rho,
            "note": "Descriptive only. The next-bar slope is not a trading signal and is before costs."}


def run(panel: pd.DataFrame, *, n_boot: int = N_BOOT, seed: int = SEED, min_coins: int = MIN_COINS,
        min_bars: int = MIN_HOLDOUT_BARS, counts: Optional[dict] = None, bounce_in_24h: bool = False) -> Result:
    """The whole confirmatory analysis on a built panel. Every verdict number comes from the holdout rows."""
    hold = panel[panel["set"] == "holdout"].reset_index(drop=True)
    fit = panel[panel["set"] == "fit"].reset_index(drop=True)
    coins = sorted(panel["coin"].unique())
    rows = {c: int((hold["coin"] == c).sum()) for c in coins}
    sample_ok = sum(v >= min_bars for v in rows.values()) >= min_coins
    nan2 = [np.nan, np.nan]
    if not sample_ok or hold.empty:
        est = estimate(hold, coins) if len(hold) > 2 * len(coins) + 1 else {"lambda": np.nan, "pi": np.nan}
        return Result(VERDICT_INSUFFICIENT, False, rows, est, None, nan2, nan2, nan2, counts=counts or {})
    hold_coins = [c for c in coins if rows[c] > 0]
    est = estimate(hold, hold_coins, bounce_in_24h)
    fit_est = estimate(fit, sorted(fit["coin"].unique()), bounce_in_24h) if len(fit) > 0 else None
    b1 = block_bootstrap(hold, hold_coins, 1, n_boot, seed, bounce_in_24h)
    b2 = block_bootstrap(hold, hold_coins, 2, n_boot, seed, bounce_in_24h)
    lam_ci, lam24_ci, pi_ci = _ci(b1["lambda"]), _ci(b2["lambda24"]), _ci(b2["pi"])
    verdict = decide(lam_ci, pi_ci, True)
    sec = secondary(hold, hold_coins, est)
    sec["pi_with_bounce_in_24h"] = float(estimate(hold, hold_coins, True)["pi"])   # original setting, descriptive
    sec["theta_ci"] = _ci(b1["theta"])
    sec["lambda_i_shrunk_ci"] = {c: _ci(b1["lambda_i_shrunk"][:, j]) for j, c in enumerate(hold_coins)}
    return Result(verdict, True, rows, est, fit_est, lam_ci, lam24_ci, pi_ci, secondary=sec, counts=counts or {})
