# Team board

The single task board for the agent team (replaces the Notion Sprint Board, Issue Tracker and Daily Log from 2026-12-08).
Notion stays as a **read-only archive** for history before that date; each migrated row links back to it.

**Rules:** one row = one task = one branch = one PR. Keep each row ≤2 lines; detail goes in the PR or `docs/handoff.md`, never
appended here night after night. Update in the same PR as the work. Status: `ready` · `doing` · `review` (PR open) ·
`blocked` (say on whom) · `hold`. Risk tier: see `docs/proposals/agent_team.md` §3. Owner: the team role.
Moving a row to Done = delete it and add one line to `docs/team/DONE.md` (date, task, PR).

## Tasks
| ID | Task | Status | Owner | Risk | Next step | Notion |
|---|---|---|---|---|---|---|
| T1 | Phase 10.0 news diffusion: slice 2, one real-data run | blocked: data + owner | Researcher | HIGH | PR #61 merged 2026-12-09; event re-count was due ~2026-12-20, not yet done; run needs ≥200 holdout events and true pub times; NEEDS MAC | [row](https://app.notion.com/p/3c7d2ab050d9813abeabeb17773fbc87) |
| T2 | Phase 10.1 Kyle's lambda estimator + teaching doc | review | Researcher | HIGH | Slice 2 real-data run in [PR #90](https://github.com/jiayutee/Algorithmic_Trading_Complete_withGUI/pull/90): MOSTLY PERMANENT, CI green, APPROVE (re-checked 2026-12-24); owner merges, then slice 3 `docs/kyle_lambda_explained.md` | [row](https://app.notion.com/p/3c7d2ab050d981b58d2ec1bdd6397ce0) |
| T3 | Phase 10.2 Hawkes process fit + teaching doc | hold | Researcher | HIGH | Wait until the Hawkes lesson is finished (Professor) | [row](https://app.notion.com/p/3c7d2ab050d9816c95b2e39d904df259) |
| T4 | Phase 9.2 Kalshi model vs implied probability: real-data run | blocked: Mac data | Researcher | HIGH | Slice 1 harness merged (PR #54, 2026-11-17); one run on the Kalshi DB; NEEDS MAC | [row](https://app.notion.com/p/3c7d2ab050d98173926ef8a0b3601888) |
| T5 | Desktop chart/status-bar freeze after data load | blocked: owner | Engineer | LOW | Owner runs desktop app with DEBUG logging until it recurs; logging already in place | [row](https://app.notion.com/p/3b7d2ab050d981d49f91f58515a4fd53) |
| T6 | Phase 5.2 Dash futures contract + margin panel | blocked: owner | Engineer | LOW | Owner picks spec source: hand table (dated) or IBKR live | [row](https://app.notion.com/p/3add2ab050d981b1bfa5cf16bfe424b0) |
| T7 | UI design slices 3-6 (numbers+fit, blotter, guard rails, workspaces) | blocked: owner | Engineer | LOW | Owner picks first slice (3 recommended); menu in `docs/artifacts/design-review3-2026-12-07.md` | - |
| T8 | Install portfolio-shadow launchd job | blocked: owner | Lead | - | NEEDS MAC; ledger started 2026-11-15, no conclusion before 180 days | - |
| T9 | Restart paper runner on current main (last restart 2026-10-14) | blocked: owner | Lead | HIGH | Owner OK, then `launchctl kickstart`; NEEDS MAC | - |
| T10 | GitHub branch protection on main (CI required) | blocked: owner | Lead | - | Needed before auto-merge goes live | - |
| T11 | Unified market data provider + live charts (all asset classes, fallbacks) | review | Engineer | MED | S2a hub in PR #70: CI green, APPROVE (re-checked 2026-12-24); owner merges, then S2b chart page incl. improvements 1–2 in `docs/proposals/unified_market_data.md` §6 (plan status merged in #75) | - |

## Open issues (bugs and gaps)
| ID | Issue | Sev | Owner | Risk | Next step | Notion |
|---|---|---|---|---|---|---|
| I1 | Paper risk gate: peak equity / day baseline refresh only when an order is sent | Med | Engineer | HIGH | Fix + test on a branch; Risk Officer review | [row](https://app.notion.com/p/3eed2ab050d981c5b742c1d382abd2b4) |
| I2 | Paper runner: a Binance 1d fetch timeout delays that symbol's bar decision | Low | Engineer | HIGH | Not seen since 11-02; fix = retry/fallback before giving up | [row](https://app.notion.com/p/40dd2ab050d981e0a6bdced81b32cf07) |
| I3 | News store quality: missing pub times, 58% duplicate DuckDuckGo headlines, 58% untagged | Med | Engineer | MED | Blocks T1; proposal in `docs/proposals/news_quality_fix_slice.md` | [row](https://app.notion.com/p/3ebd2ab050d981c2aef7f6fb701f1101) |
| I4 | Kalshi collector loses slots when the Mac sleeps | Med | Lead | - | Owner: keep Mac awake on AC, or catch-up-on-wake job | [row](https://app.notion.com/p/3edd2ab050d981f6a3d7f28c10cb0a58) |
| I5 | Dash missing 5 critical features vs desktop | Med | Engineer | LOW | Overlaps T7; only if Dash should become primary | [row](https://app.notion.com/p/3bfd2ab050d98108a65ed0a4f8004490) |
| I6 | IBKR connector not wired into BrokerManager | Med | Engineer | HIGH | Owner sign-off (paused since 2026-08-14) | [row](https://app.notion.com/p/3bcd2ab050d9819db41cdf9b402d0bc2) |
| I7 | OpenBB equity/news broken upstream; Yahoo fallback absorbs it | Med | Engineer | MED | Owner: accept Yahoo-only, paid provider, or wait | [row](https://app.notion.com/p/390d2ab050d981f4a65ed4fdf9365d61) |
| I8 | OpenBB news returns 0 for BTCUSDT | Low | Engineer | MED | Map crypto tickers or skip OpenBB for crypto | [row](https://app.notion.com/p/399d2ab050d981bbbcd7e92edb7eabef) |
| I10 | Chart temp-file render + DataLoadWorker have no automated tests | Low | Engineer | LOW | Offscreen Qt test (skips in CI) | [row](https://app.notion.com/p/3b2d2ab050d98120a18fd4f6d7c13b76) |
| I11 | Two tests in `tests/test_experiments_9_2.py` fail in the cloud container, also on main; CI is green | Low | Engineer | LOW | PR #90 suspects the newer scikit-learn there; confirm, then pin or adapt | - |
| I12 | News published inside a bar is attached to that same bar (found during I9); leaks if used at bar open | Med | Researcher | HIGH | Confirm in code whether features see it before bar close; then decide on a fix | - |

**I10 is done** (#95, merged 2026-12-24); its row stays until #94 merges, because removing it now would conflict with that PR.

14 obsolete Mac-era issues were closed in Notion on 2026-12-08 at the owner's request (Solution field says why).

## Nightly log
The Daily Log moves to the "Last task" block in `docs/handoff.md` (current state) and Telegram (the nightly summary).
No per-night rows: they were ~3 KB a night of mostly repeated text that every run had to re-read.
2026-12-12 · team · debrief 2026-12-12 (Reviewer auto-merge) · #74
2026-12-13 · T2 · Kyle's lambda pre-registration (owner merge) · #65
