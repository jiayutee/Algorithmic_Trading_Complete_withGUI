# Design review #3 (2026-12-07) — board task T7

Reviewed on main `fc9a005`, after design slices 1 and 2 (merged). The full report, with screenshots and a wireframe of the
proposed Trade screen, is the private artifact https://claude.ai/artifact/9jKSry8oMbXv5aVjmbJheb. This file is the repo copy
of its findings and the slice menu the owner picks from (BOARD T7). Prices in the review were synthetic (cloud container);
layout and logic findings do not depend on them.

**Verdict:** both apps get safety right (paper mode always visible, one-click kill switch, review step, price age), but it is
still a chart page, not a trading desk: the desktop doesn't fit 1920px, the web header wraps, working orders can't be
cancelled, and the two apps show different numbers for the same account.

## Ranked problems
| # | Problem | Where | Fix | Size |
|---|---|---|---|---|
| 1 | Desktop window minimum width 1963px; mode badge, kill switch, Account card fall off a 1440/1920 screen; Research watchlist collapses | Desktop | Move header buttons into chart toolbar/panels; side panels shrink+scroll; 1280px minimum | M |
| 2 | Working orders can't be cancelled; Orders table shows filled qty (pending limit reads qty 0, no price) | Both | Split Working (qty, price, Cancel) and Fills | S |
| 3 | Apps disagree on the account (web equity $99,472 vs desktop cash $72,602 under "Account"; P&L differs) | Both | One account-summary function in `core/trading_status`, labelled numbers | S |
| 4 | Web header wraps at 1440px; ~450px empty band under the chart | Web | One-row header; chart height follows right column | S |
| 5 | Workspaces only swap bottom tabs; backtest squeezed into 330px card | Both | Research/Automate get their own main area | M |
| 6 | Manual orders skip the risk limits | Both | Same risk gate in the order review, block over-limit entries unless overridden | M |
| 7 | No keyboard shortcuts | Both | Ctrl/⌘K search, B/S ticket, Enter/Esc, F9 kill (confirm) | S |
| 8 | Empty charts show meaningless axes | Both | Hide axes, show one hint line | S |
| 9 | Blocked review button looks clickable | Web | Disabled style; problem next to the field | XS |
| 10 | Phone width unusable (3 columns at 390px) | Web | Stack below 768px | M |
| 11 | Markets workspace differs (desktop has News only) | Desktop | Decide link-out vs port; record in parity doc | S/L |
| 12 | Web theme CSS loads from a CDN | Web | Ship Darkly CSS in `dash_app/assets` | XS |

## Wrong numbers found
- Position row unrealized P&L shows +0.00 (stale stored `pnl`) while Last is fresh: compute qty × (last − avg) in `core/trading_status.py` `position_rows`.
- Pending limit shows qty 0.0000: table prints `filled_qty` (`dash_app/callbacks.py`, desktop Orders table likewise).
- Desktop panel title "P_L": Qt mnemonic; use "P&&L" in `ui/main_window.py`.
- Desktop "Account" = cash in red, web = equity in green (see #3).

## Slice menu (owner picks one; each = one PR with tests, both apps)
| Slice | Contents | Effort |
|---|---|---|
| **3. Numbers and fit** (recommended first) | Fix uP&L row, order qty, "P_L"; shared account summary (equity, cash, buying power, day P&L); desktop fits 1280px; web one-row header, no gap; local theme CSS; empty-state charts; disabled review button | 1–2 days |
| 4. Blotter | Working orders tab with Cancel / Cancel all; Fills tab with fees; time in force; activity log with CSV export | 2–3 days (touches paper broker) |
| 5. Guard rails | Risk check in the order review; bracket stop/target; alerts (price, limit, runner halted) on screen + Telegram | 3 days |
| 6. Workspaces and speed | Research/Automate main areas; hotkeys; remember layout; desktop Markets decision; phone stacking | 3–4 days |

Why slice 3 first: it fixes numbers that are wrong today and makes the desktop usable on a normal screen, which every later slice depends on.
