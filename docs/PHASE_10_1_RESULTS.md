# Phase 10.1 results: Kyle's lambda on real data

Run once on 2026-12-21 under [the pre-registration](PHASE_10_1_PREREGISTRATION.md) (amendment A1 applied). Numbers:
`training_ground/results/phase_10_1_kyle_lambda.json`. Code: `training_ground/experiments_10_1.py`, `core/kyle_lambda.py`.

> **VERDICT: MOSTLY PERMANENT.** Holdout lambda = 1.04 bp per 1% of normal hourly turnover, 95% interval [0.97, 1.13].
> Permanence ratio pi = 1.06 [0.88, 1.23], entirely above 0.5. All 8 coins have 6,984 usable holdout bars (bar: 4,000).

## In plain language
When net taker buying in an hour equals 1% of a coin's normal hourly turnover, the price is about 1 bp higher (0.01%) in that hour, and
24 hours later on average the move is still there.
**Worked number, BTC:** a normal hour turned over about $54M in the holdout, so 1% is $540k of net buying. BTC's lambda is 0.97, so that goes with
a 0.97 bp rise: about $0.97 on a $10,000 holding.

## What it does not show
- **pi near 1 does not prove that takers are informed.** If hourly returns are close to unpredictable, *anything* that moves together with the
  price in an hour shows pi near 1, including buyers who only chase a rise. The result rules out a mostly temporary squeeze (pi below 0.5);
  it cannot separate information from simultaneity.
- **No edge.** Lambda is a same-hour relation: the flow is known only once the move has happened. The next-hour slope is 0.02 bp per 1%, about 2% of
  the same-hour one, given without an interval and before costs.
- **Lambda is not a constant.** It was 1.94 in the fit period (2024-12 to 2026-02) and 1.04 in the holdout (2026-02 to 2026-11). pi was
  about 1 in both (1.00 and 1.06). The cause was not studied.
- One venue, one two-year regime, hourly bars.

## Per coin (holdout, bp per 1% of the coin's own normal hourly turnover)
| Coin | Own data | Shrunk | 95% interval | Own-data weight | Normal hour, $M |
|---|---|---|---|---|---|
| ADA | 2.214 | 2.208 | [2.03, 2.39] | 0.996 | 1.31 |
| ETH | 1.180 | 1.180 | [0.90, 1.50] | 0.998 | 29.61 |
| LINK | 1.166 | 1.166 | [1.00, 1.39] | 0.998 | 1.07 |
| XRP | 0.982 | 0.982 | [0.77, 1.20] | 0.996 | 6.46 |
| BTC | 0.970 | 0.970 | [0.86, 1.09] | 0.998 | 53.99 |
| LTC | 0.795 | 0.795 | [0.66, 0.95] | 0.998 | 0.77 |
| BNB | 0.794 | 0.795 | [0.70, 0.90] | 0.998 | 3.85 |
| TRX | 0.241 | 0.241 | [0.19, 0.28] | 0.999 | 1.48 |

- **Shrinkage did almost nothing** (weights above 0.99): with about 7,000 bars per coin, each estimate is far more precise than the spread between
  coins. The weights use classical OLS errors; the bootstrap intervals are about 2 to 6 times wider, so the true weights are somewhat lower.
- **The population lambda interval is for these 8 coins**, not for coins in general: days are resampled, coins are not.
- **Thin coins, higher lambda? Not visible here:** Spearman 0.05 with log volume. Lambda is measured against each coin's own turnover, which
  already removes most of the size effect. In dollars it is plain: $1M of net buying goes with about 1.8 bp in BTC and 170 bp in ADA (straight-line
  arithmetic from the table; $1M is far outside ADA's normal hour).

## Other descriptive numbers
- theta (bounce) = 4.80 bp [4.21, 5.33]. Leaving it out raises lambda from 1.04 to 1.13, about 9%.
- pi with the bounce term in the 24 h fit (the setting before A1) = 0.97, so A1 made little difference on real data.
- The sentiment control (secondary item 5) **was not run**: it needs the Mac's news store.

## Checks
- 18,240 of 18,240 hourly bars for every coin: no gaps, no zero-volume bars. Two downloads gave identical hashes (stored in the JSON).
- A separate re-computation that does not use `core/kyle_lambda.py` gave the same 16 coin slopes and the same theta to 4 decimals.
- The runner was committed before the run and refuses to run again while the result file exists.

**What would change this reading:** a pi interval reaching 0.5 in a later, untouched period, or on another venue.

Next: slice 3, the teaching doc `docs/kyle_lambda_explained.md`.
