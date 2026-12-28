# Quant curriculum (Professor's plan for JiaYu)

Style: intuition → small worked number → math; one step at a time with a check question; brief.
The order is a proposal; the owner can reorder any time. Each lesson ties to real project work.

## Progress
| # | Lesson | Status | Project link |
|---|---|---|---|
| 1 | News / sentiment diffusion | Done | Phase 10.0 (slice 1 harness merged) |
| 2 | Kyle's lambda (price impact) | Done | Phase 10.1 (BOARD T2) |
| 3 | Hawkes processes (events that trigger events) | In progress | Phase 10.2 (BOARD T3), notebook 10.2 |

Hawkes steps: intensity λ(t) with μ, α, β ✓ · branching ratio n = α/β and family size 1/(1−n) ✓ · long-run rate μ/(1−n) ✓ ·
log-likelihood ✓ · numerical fitting ✓ · Kalshi timing link ✓ · reading n (interval ✓, AIC ✓, n near 1 = suspect ✓) · **next: goodness of fit**. Review sheet: `docs/lessons/03-hawkes.md` (2026-12-20: added "when does Hawkes win?" preview; 2026-12-27: check questions 1-3 answered correctly, 5 answered in the lesson, 4 pending).

## Next tracks (proposed order)
4. **Returns, volatility and fat tails:** log returns, why daily vol scales with √t, why crashes are more common than a normal curve says.
5. **Hypothesis tests without fooling yourself:** p-values, multiple testing, p-hacking, why this project pre-registers.
6. **Honest backtesting:** look-ahead, survivorship, costs and slippage, walk-forward and purging, deflated Sharpe.
7. **Risk and sizing:** Sharpe/Sortino/drawdown, Kelly and fractional Kelly, volatility targeting (why Phase 6.6 didn't help).
8. **Time series:** stationarity, autocorrelation, momentum vs mean reversion (the Phase 6.7-6.9 trend filter).
9. **Portfolio construction:** correlation, diversification, equal weight vs risk parity (Phase 14 shadow ledger).
10. **Market microstructure II:** order books, spreads, market vs limit orders, execution cost.
11. **Prediction markets and options basics:** implied probability, Kalshi pricing, arbitrage after fees, option payoffs and Greeks.
12. **ML for finance:** label leakage, walk-forward CV, why an AUC near 0.5 is normal, feature importance traps.
