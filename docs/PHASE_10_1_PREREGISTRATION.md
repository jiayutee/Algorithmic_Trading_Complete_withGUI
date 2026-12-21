# Phase 10.1 pre-registration (APPROVED 2026-12-13; amendment A1 2026-12-21): how much does order flow move crypto prices (Kyle's lambda)?

Written 2026-12-08 by the nightly work session (Quant Researcher role, BOARD T2), **before any estimator code exists and before any
real-data number has been computed.** Status: **APPROVED by the owner on 2026-12-13 ("merge" in the project thread after the walkthrough; decisions a and b at the defaults; no protocol change).** No real-data number exists yet. After approval
the protocol is frozen; any change is a dated amendment made before the real-data run. Phase 10.1 is a LEARNING exercise (the Kyle's lambda
lesson is done, see the notebook): the bar is that the owner can read the result and explain it, not only that tests pass.

## The question in plain language
When buyers who cross the spread outnumber sellers in an hour, the price rises. **By how much per unit of net buying (lambda), does that move
stay (information) or fade (a temporary liquidity squeeze), and does lambda differ between coins?** The model, from the lesson:

    r_{i,t} = a_i + lambda_i * x_{i,t} + theta * dD_{i,t} + e_{i,t}

- `r_{i,t}`: log return of coin i over hourly bar t (close to close), in basis points.
- `x_{i,t}`: **signed order flow**, net taker-buy quote volume in bar t divided by the coin's mean hourly quote volume over the 30 days that
  end before bar t (past data only). x = 0.01 means net buying worth 1% of a normal hour's turnover. Net taker-buy quote volume =
  `2 * TakerBuyQuote - QuoteVolume` from the Binance kline (the aggressor side; buys that lift offers minus sells that hit bids).
- `lambda_i`: price impact, in bp per 1% of normal hourly turnover. Kyle (1985): higher when the market maker thinks flow carries more information.
- `dD_{i,t} = D_{i,t} - D_{i,t-1}`, `D = sign(net flow)`: the **transitory** (bid-ask bounce) term of the lesson's first correction. `theta` is
  pooled across coins (one value): the lesson gives no reason for it to differ by coin, and pooling saves data.
- **Hierarchical lambda** (the lesson's third correction): each coin's lambda_i is shrunk towards the population mean with precision weights,
  `w_i = tau^2 / (tau^2 + se_i^2)`, where tau^2 (between-coin variance) is estimated from the data (DerSimonian-Laird). No hand-set penalty.

The lesson's second correction (a sentiment control gamma) is **not** in the confirmatory model: hourly sentiment exists only from 2026-09 and
only on the Mac's news store. It is a descriptive check (section "Secondary, descriptive").

## Data (fixed)
- **Coins:** the 8 coins of the Phase 14.1 shadow ledger, so results line up with an existing universe: BTC, ETH, BNB, XRP, ADA, LTC, LINK, TRX
  (all `*USDT`, Binance spot).
- **Bars:** Binance spot **1h** klines, fields open time, close, quote volume, taker-buy quote volume, trade count. Completed bars only.
  Source: `https://data-api.binance.vision/api/v3/klines` (Binance's public market-data mirror: same fields as api.binance.com, including
  taker-buy quote volume; free, no key). `core/order_flow_data.py` points at api.binance.com, which is geo-blocked in the cloud (HTTP 451), so
  slice 1 switches its base URL and adds the two quote-volume columns it currently drops. Fallback if that host fails: the daily zip archives
  on `data.binance.vision` (identical kline columns).
- **Window:** bars opening from **2024-12-01 00:00 UTC to 2026-11-30 23:00 UTC** (two years, fixed end, so the run date does not change the data).
- **Warm-up:** the fetch starts **30 days early, at 2024-11-01 00:00 UTC**. Those warm-up bars are used only for the 30-day volume mean and the
  600-of-720 history rule; no warm-up bar is ever a regression row. So the first window bar already has a full past-only normaliser.
- Bars with zero volume, or whose coin has fewer than 600 bars in the 720 before them, are dropped and counted. No other filtering, no outlier
  trimming.

## Evaluation (fixed now, before any data is looked at)
- **Split by time:** the first 60% of the window (bars opening before **2026-02-12 00:00 UTC**) is the fit set; the rest is the holdout.
  Every verdict number comes from the holdout.
- **Boundary:** a fit-set row is used only if its whole 25-bar forward sum (below) ends before the split, so the **last 24 bars of the fit set
  are dropped** (counted) from both the same-bar and the 24 h regressions; no fit-set number touches a holdout return. Holdout rows near the end
  of the window whose 25-bar sum would run past 2026-11-30 23:00 UTC are likewise dropped from both regressions, so lambda and lambda24 always
  use the same rows. The fit set is used only to check the harness runs on real data and to report the same numbers for comparison.
- **Minimum sample:** at least 6 of the 8 coins with at least 4,000 usable holdout bars each, otherwise **INSUFFICIENT DATA**.
- **Estimation:** one stacked least-squares regression over all coins (coin intercepts, coin-specific lambda_i, one pooled theta), then
  DerSimonian-Laird shrinkage of the lambda_i. Population lambda = the precision-weighted mean.
- **Uncertainty:** day-block bootstrap (1-day blocks; 2-day blocks for lambda24 and pi, see weaknesses), 2,000 draws, resampling whole UTC days **for all coins together** (keeps the cross-coin correlation).
  Seed 101.

### Primary result: permanence of the impact (the part that is a real test)
Contemporaneous lambda > 0 is close to guaranteed: a taker order consumes the book, so the price moves with it in the same bar. That is a
sanity check, not a discovery. The informative question is whether the move **stays**. Define, per coin, the 24-hour impact

    CR_{i,t}(24) = r_{i,t} + r_{i,t+1} + ... + r_{i,t+24}    regressed on x_{i,t} (same controls)  ->  slope lambda24_i

That is **25 bars: the same bar plus the next 24 hours**, so lambda24 contains the same-bar impact and pi measures how much of it is left.

and the **permanence ratio** `pi = lambda24 / lambda` (population, shrunk values). pi = 1: the whole move stays (information, Kyle's story).
pi = 0: it fully reverses (a liquidity squeeze that market makers are paid to absorb).

- **Verdict MOSTLY PERMANENT** if the holdout 95% interval of pi lies entirely above 0.5.
- **Verdict MOSTLY TRANSITORY** if it lies entirely below 0.5.
- **Verdict UNDETERMINED** otherwise (the interval straddles 0.5). Reported as such; no second attempt with another horizon.
- **Gate:** the verdict is only issued if the population lambda's holdout 95% interval excludes 0 and is positive. If not, the verdict is
  **NO MEASURABLE IMPACT** (that would point to a data or construction error first, and is reported, not fixed after the fact).

### Secondary, descriptive (no pass/fail)
1. Shrunk lambda_i per coin with intervals, own-data vs shrunk side by side (the lesson's table, on real coins), and the shrinkage weight w_i.
2. Kyle's cross-section: Spearman rank correlation of shrunk lambda_i with log mean hourly quote volume. Theory says thinner coins have higher
   lambda. Eight coins give little power; reported as a picture, not a test.
3. theta (bounce) with interval, and how much lambda changes when the dD term is left out (the "omitting bounce inflates lambda" claim).
4. Predictive slope: r_{i,t+1} on x_{i,t}. Stated plainly whatever its sign: this is **not** a trading signal, and any value is before costs.
5. **Sentiment control (NEEDS MAC):** for 2026-09-01 onwards only, the model refit with gamma * s_{i,t} (hourly mean sentiment of that coin's
   headlines, 0 when none) to see whether lambda shrinks. Different window and few events: descriptive only.

## Known weaknesses, stated in advance
- **Taker side is an approximation** of who was informed. Market makers also take liquidity; informed traders also post limit orders.
- **One venue.** Binance spot is a large share of volume but not all; flow on other venues and on perpetual futures is not seen.
- **Simultaneity.** Within an hour, rising prices also attract buyers (momentum chasers), so part of lambda is price causing flow. The 24 h
  permanence test does not remove this; it only says whether the joint move lasts.
- **Hourly aggregation** hides the bounce that lives inside the hour, so theta will be small and lambda is an hourly, not per-trade, impact.
- **Two years in a mostly bull-then-chop regime.** Results describe this period.
- **Overlapping forward sums.** Consecutive 25-bar sums share 24 bars and can cross a day-block edge, so a 1-day block bootstrap slightly
  understates the uncertainty of lambda24 and pi. The interval for lambda24 and pi therefore uses **2-day blocks** (still 2,000 draws, seed 101);
  lambda and the gate keep 1-day blocks.
- **Data reachability:** the run uses data-api.binance.vision, reachable from the Default cloud environment (reviewer check 2026-12-08;
  api.binance.com is geo-blocked there). The harness (slice 1) needs no network.

## Slices (each on its own task branch and PR)
1. **Synthetic harness:** `core/kyle_lambda.py` (flow construction, stacked regression, DL shrinkage, permanence ratio, day-block bootstrap,
   verdict) and `tests/test_kyle_lambda.py`: recovers planted lambda_i, theta and pi (pi = 1 and pi = 0 cases) within tolerance; returns
   UNDETERMINED / NO MEASURABLE IMPACT on noise at about the stated rate; INSUFFICIENT DATA below the sample bar. No real data read.
2. **Real-data run**, once, after approval and slice 1 merged: `training_ground/results/phase_10_1_*.json` with the verdict line. Runs in the
   cloud (Default environment) from data-api.binance.vision.
3. **Teaching doc** `docs/kyle_lambda_explained.md`: the three characters, a worked number from the real result, the shrinkage table on real
   coins. The Professor may reuse it.

## What this is not
Not a trading signal, a forecast or a profit claim. No order path, no change to the paper runner. Nothing tested in this project so far beats
buy-and-hold after costs (Phases 6.5-6.9); this phase does not test a strategy at all.

## Owner decisions (resolved 2026-12-13: both defaults accepted)
a. **Universe = the 8 shadow-ledger coins, window 2024-12-01 to 2026-11-30, 60/40 time split.**
b. **1h bars, flow normalised by 30-day mean hourly quote volume, 24 h permanence horizon, 0.5 threshold for pi.**

## Amendments
**A1 (2026-12-21, approved by the owner in the project thread: "ok, and merge it"; made BEFORE any real-data number exists).**
The 24 h regression (lambda24) no longer contains the bounce term dD; the same-bar regression (lambda) keeps it.
- **Why:** the slice-1 harness (PR #79) showed that dD in the 24 h regression biases pi down whenever earlier flow reverses inside
  the 24 h window. dD_t = D_t - D_{t-1} carries the previous bar's side; the 25-bar sum contains that bar's slide-back; the fit uses
  dD to explain it, and because dD also moves with x_t, it takes credit from lambda24. On synthetic data with planted pi = 0 / 0.5 / 1
  the original setting read about -0.50 / 0.25 / 1.00 (pi = 0.5 would have been called MOSTLY TRANSITORY); without dD in the 24 h fit
  it read about -0.02 / 0.49 / 1.01.
- **Changed:** only the controls of the lambda24 regression ("same controls" becomes "coin intercepts and coin lambdas, no dD").
  Everything else (data, window, split, shrinkage, bootstrap, thresholds, verdict rule) is unchanged.
- **Reported alongside, descriptive only:** pi with dD in the 24 h fit (the original setting), so the size of the difference is visible.
