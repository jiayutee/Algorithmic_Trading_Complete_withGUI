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
| T1 | Phase 10.0 news diffusion: slice 2, one real-data run | blocked: data + owner | Researcher | HIGH | PR #61 review (owner); re-count events ~2026-12-20; run needs ≥200 holdout events and true pub times; NEEDS MAC | [row](https://app.notion.com/p/3c7d2ab050d9813abeabeb17773fbc87) |
| T2 | Phase 10.1 Kyle's lambda estimator + teaching doc | ready | Researcher | HIGH | Lesson done (owner, 2026-12), teaching hold cleared; draft pre-registration first | [row](https://app.notion.com/p/3c7d2ab050d981b58d2ec1bdd6397ce0) |
| T3 | Phase 10.2 Hawkes process fit + teaching doc | hold | Researcher | HIGH | Wait until the Hawkes lesson is finished (Professor) | [row](https://app.notion.com/p/3c7d2ab050d9816c95b2e39d904df259) |
| T4 | Phase 9.2 Kalshi model vs implied probability: real-data run | blocked: Mac data | Researcher | HIGH | Slice 1 harness merged (PR #54, 2026-11-17); one run on the Kalshi DB; NEEDS MAC | [row](https://app.notion.com/p/3c7d2ab050d98173926ef8a0b3601888) |
| T5 | Desktop chart/status-bar freeze after data load | blocked: owner | Engineer | LOW | Owner runs desktop app with DEBUG logging until it recurs; logging already in place | [row](https://app.notion.com/p/3b7d2ab050d981d49f91f58515a4fd53) |
| T6 | Phase 5.2 Dash futures contract + margin panel | blocked: owner | Engineer | LOW | Owner picks spec source: hand table (dated) or IBKR live | [row](https://app.notion.com/p/3add2ab050d981b1bfa5cf16bfe424b0) |
| T7 | UI design slices 3-6 (numbers+fit, blotter, guard rails, workspaces) | blocked: owner | Engineer | LOW | Owner picks first slice (3 recommended); review artifact in project memory | - |
| T8 | Install portfolio-shadow launchd job | blocked: owner | Lead | - | NEEDS MAC; ledger started 2026-11-15, no conclusion before 180 days | - |
| T9 | Restart paper runner on current main (last restart 2026-10-14) | blocked: owner | Lead | HIGH | Owner OK, then `launchctl kickstart`; NEEDS MAC | - |
| T10 | GitHub branch protection on main (CI required) | blocked: owner | Lead | - | Needed before auto-merge goes live | - |
| T11 | Unified market data provider + live charts (all asset classes, fallbacks) | blocked: owner | Lead→Engineer | MED | Owner OKs `docs/proposals/unified_market_data.md`, then slice S1 | - |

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
| I9 | Test gap: tz-naive price index path in news merge; `interval_to_pandas_freq` untested | Low | Engineer | LOW | Two small tests; good first auto-merge task | [row](https://app.notion.com/p/3b2d2ab050d981809299dc86f415dee5) |
| I10 | Chart temp-file render + DataLoadWorker have no automated tests | Low | Engineer | LOW | Offscreen Qt test (skips in CI) | [row](https://app.notion.com/p/3b2d2ab050d98120a18fd4f6d7c13b76) |

## Proposed to close (obsolete since the move to cloud scheduling, 2026-12-07); owner confirms
Mac-sleep lost overnight cycles ([Day 148](https://app.notion.com/p/421d2ab050d981c594f4f51b247ffd87), [141](https://app.notion.com/p/41ad2ab050d981a880e5f2b7428446c9),
[135](https://app.notion.com/p/415d2ab050d981deb589d6abd9ae4287), [134 race](https://app.notion.com/p/412d2ab050d981f5bf40e28d0894314f),
[123/124](https://app.notion.com/p/408d2ab050d981b89cfed405c9b47540), [93 race](https://app.notion.com/p/3e9d2ab050d981e992fac99fbc8c8cca),
[Day 58](https://app.notion.com/p/3c6d2ab050d981488b31d6fcef296fd7), [4-night silence](https://app.notion.com/p/3cad2ab050d981748423c343ed3a0434));
[Telegram .env denial](https://app.notion.com/p/3e2d2ab050d98105bedacbb5e56e07a2) (cloud has the keys);
[Telegram 11-20 outage](https://app.notion.com/p/41fd2ab050d981fbaa6eeba58c9e624d) (transient);
[stale day counter](https://app.notion.com/p/415d2ab050d981f1864aca149c91aa77) (fixed in CLAUDE.md);
[stale Sprint row](https://app.notion.com/p/3bcd2ab050d981e8942bc6b64f0816e7).
Still needs an owner action, then close: [hung zsh pid 24495](https://app.notion.com/p/420d2ab050d9810bbe1ecbfddfc0ebf4) (`kill 24495` on the Mac, if still alive);
[Telegram listener errors](https://app.notion.com/p/3bed2ab050d981f790faf27c6b978fb9) (check the listener log once).

## Nightly log
The Daily Log moves to the "Last task" block in `docs/handoff.md` (current state) and Telegram (the nightly summary).
No per-night rows: they were ~3 KB a night of mostly repeated text that every run had to re-read.
