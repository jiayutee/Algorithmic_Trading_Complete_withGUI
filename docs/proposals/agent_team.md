# Proposal: AlgoTrader agent team ("the company")

Status: DRAFT for owner review, 2026-12-08. Nothing here is wired up yet. Owner decisions 2026-12-08: **low-risk auto-merge**;
the six roles below; **token-thrifty** (§9); board = **repo file** `docs/team/BOARD.md` (Notion becomes a read-only archive);
Mac jobs may run whenever the laptop is awake (§10).

## 1. Why change anything
| Today | Effect |
|---|---|
| The owner reviews and merges every PR | The team can never move faster than the owner's review time |
| 8 specialists are file-area templates (~40 lines, some point to files that no longer exist) | Nobody owns review, research quality, risk or teaching |
| `orchestrator.agent.md` (338 lines) still targets the 2026-08-18 launch and the Mac; cloud task prompts override it | Two sources of truth that drift |
| `.claude/agents` is a hand copy of `.github/agents` | Silent drift |
| PR feedback is never written back into prompts | Agents repeat the same mistakes |
| Cloud runs can't see Mac data | Most research is "NEEDS MAC" and gets skipped |

## 2. The roles
Each role is one agent file (`.claude/agents/<role>.md`, single source; the `.github` copy is generated). A role has a
mission, what it may write, what it must never do, and what it hands off to whom.

| Role | Mission | Writes | Never | Hands off to |
|---|---|---|---|---|
| **Team Lead** | Turns the plan + board into ≤6 tasks a night, assigns roles, writes the brief/debrief, keeps records true | Notion board, Daily Log, `docs/handoff.md` | Code; merging | Engineer, Researcher, Professor |
| **Engineer** | Implements one task per branch; replaces the 8 file specialists (their checklists become skills) | Code + tests on `team/<task>` branches | Push to main; touch HIGH paths without a Risk Officer sign-off | Reviewer |
| **Reviewer / QA** | Reviews every PR before the owner sees it; merges LOW-risk PRs that pass the gate | PR reviews, merge of LOW PRs | Merge MEDIUM/HIGH; approve its own work | Owner (MEDIUM/HIGH), Team Lead |
| **Quant Researcher** | Pre-registrations, statistics, experiment design, honest verdicts (the "mathematician") | `docs/PHASE_*`, `training_ground/` | Run a confirmatory test twice; change a bar after seeing numbers | Reviewer, Professor |
| **Risk Officer** | Veto on anything that touches money paths; checks guard defaults on every run | Review comments only | Write code | Owner |
| **Professor** | Teaches the owner a broad quant curriculum (§2a), one short lesson at a time, using the project's own data where possible | `docs/lessons/`, notebook | Change code or research results | Owner |

### 2a. Professor curriculum (living file: `docs/lessons/CURRICULUM.md`)
Teaching style (owner preference): plain intuition first, a small numeric example, then the math; one step at a time with a
check question; brief. Progress so far: 1 news/sentiment diffusion (done), 2 Kyle's lambda (done), 3 Hawkes (in progress:
next = reading n from a real fit, then the Kalshi timing link). Proposed next tracks, each tied to project work:
- **Statistics for trading:** returns and log-returns, volatility and fat tails, hypothesis tests and p-hacking, bootstrap, multiple testing (why pre-registration).
- **Backtesting honestly:** look-ahead and survivorship bias, walk-forward, purging, overfitting (deflated Sharpe), transaction costs.
- **Risk and sizing:** Sharpe/Sortino/drawdown, Kelly and fractional Kelly, volatility targeting (why Phase 6.6 didn't help), correlation and portfolio construction.
- **Time series:** stationarity, autocorrelation, mean reversion vs momentum (Phase 6.7-6.9 trend filter), regime changes.
- **Market microstructure:** order books, spreads, slippage, market impact (builds on Kyle), execution algorithms.
- **Derivatives and prediction markets:** options payoff and Greeks basics, implied probability, Kalshi pricing and arbitrage.
- **ML for finance:** labels and leakage, walk-forward CV, why AUC ~0.5 is normal, feature importance pitfalls.
The Professor proposes the order; the owner can reorder any time.

## 3. Risk tiers (decides who may merge)
Classified from the PR's changed paths; the highest tier of any file wins.

- **LOW, Reviewer may auto-merge:** `docs/**` (except `docs/PHASE_*` pre-registrations), `tests/**`, `dash_app/**`,
  `ui/**`, `core/design_tokens.py`, `core/ui_options.py`, `docs/lessons/**`.
- **MEDIUM, owner merges:** everything else (`core/**`, `strategies/**`, `scripts/**`, `.github/**`, `.claude/**`, `CLAUDE.md`, `AGENTS.md`).
- **HIGH, owner merges + Risk Officer review required:** `brokers/**`, `core/execution/**`, `core/trading_status.py`,
  `docs/PHASE_*`, `training_ground/results/**`, anything reading `LIVE_*` env vars, credentials, `requirements*.txt`.

A script (`scripts/pr_risk.py`, slice 1) computes the tier, so the rule isn't left to the agent's judgment.

## 4. Auto-merge gate (all must hold)
1. Tier is LOW per `scripts/pr_risk.py`.
2. CI green on the PR's latest head commit (pending = not green).
3. The Reviewer agent posted an approving review using the checklist in §6, and it is a different session from the author.
4. Diff under ~400 changed lines; no deleted tests; no new dependency.
5. Merge commit (not squash), per AGENTS.md.
6. The merge is reported in that night's debrief with the PR link, so the owner can revert it.

## 5. How agents coordinate
- **Board = `docs/team/BOARD.md`** in the repo (decided 2026-12-08). Why a file: every agent can read it without a connector,
  it costs a few KB instead of tens of KB of Notion rows, changes are reviewed in PRs, and git keeps history. One row = one
  task = one branch = one PR. Notion stays as a read-only archive (each migrated row links to its Notion page).
- **Handoff between agents = the PR.** The author writes problem / change / evidence / limits; the Reviewer replies with
  findings; the author fixes on the same branch. No side channels.
- **Handoff between nights = `docs/handoff.md` "Last task"** (unchanged).
- **Owner channel:** Telegram for the nightly summary and alerts; the project chat for decisions (cards).

## 6. Reviewer checklist (the "training data" for review)
Correctness bug? Tests cover the change and would fail without it? Matches CLAUDE.md/AGENTS.md rules? Handoff + plan updated?
Claims match evidence (no "done" for unmerged, no edge claimed)? Any path in a higher tier than the label says?
Every rejection reason is also appended to `docs/team/LESSONS.md` (see §8).

## 7. Escalate to the owner only when
A HIGH-tier change is needed; a pre-registered rule would have to change; two roles disagree after one round; the same task
failed twice; a cost/budget limit is hit; anything would leave the project (email, posts, real orders). Everything else: decide,
record why, continue.

## 8. Feedback loop (how the team gets better)
- `docs/team/LESSONS.md`: one line per lesson, `date · role · rule · source PR`. Every role prompt says "read LESSONS.md first".
- When a lesson recurs 3 times, it gets promoted into the role prompt or CLAUDE.md (by a MEDIUM PR the owner approves).
- Weekly scorecard in the Friday debrief: PRs opened / auto-merged / owner-merged / rejected / reverted, per role.
  Any revert of an auto-merge pauses auto-merge until the owner re-enables it.

## 9. Schedule and token budget (owner: "don't run out of tokens easily")
Same overnight window, fewer and leaner runs:
| Slot (Berlin) | Run | Model | Cap |
|---|---|---|---|
| 23:12 | Team Lead: plan ≤3 tasks into BOARD.md + Telegram brief | smaller model (Sonnet) | short; reads BOARD + handoff block only |
| 23:28 | Engineer/Researcher work session (one session, plays the role per task) | default | ≤3 tasks; stop at the first blocker |
| 00:28 | Reviewer pass: review new PRs, auto-merge LOW ones that pass §4 | smaller model | review only, no new features |
| 01:22 | Debrief: overwrite handoff block + Telegram summary | smaller model | no Notion, no long reads |
| Sun 23:40 | Professor: next lesson draft into `docs/lessons/` | default | one lesson |
Token rules: read the handoff "Last task" block and BOARD.md, not the whole history; no per-night Notion rows; short
role prompts (≤60 lines each); subagents only when a task truly splits; skip the night if BOARD has nothing `ready`.
The CariGaji window (02:00-16:00) and the owner's window (19:30-23:00) stay free.

## 10. Mac data (approved: run whenever the laptop is awake)
A small launchd job (hourly while awake, runs at most once a day) pushes a read-only JSON snapshot (news counts by source and
timestamp quality, Kalshi collector status, shadow ledger, paper account summary, collector health; no keys, no raw DBs) to a
`data-snapshots` branch, so cloud roles can plan with real numbers. NEEDS MAC tasks still need the owner's machine.

## 11. Rollout (each slice its own PR)
0. (PR #62) Board file migrated from Notion: `docs/team/BOARD.md`, `DONE.md`, `LESSONS.md`.
1. (PR #62) Role files + `scripts/pr_risk.py` + AGENTS.md/CLAUDE.md update for low-risk auto-merge + `docs/lessons/CURRICULUM.md`; regenerate `.github/agents`.
2. Rewrite the orchestrator runbook for the cloud only and the file board (drop Notion/Mac/launch-date parts); replace the scheduled tasks per §9.
3. Add the Reviewer and Professor scheduled tasks.
4. Mac snapshot job (if approved).
5. After 2 weeks: review the scorecard together and adjust the tiers.
