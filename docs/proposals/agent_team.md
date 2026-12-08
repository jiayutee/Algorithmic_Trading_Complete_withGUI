# Proposal: AlgoTrader agent team ("the company")

Status: DRAFT for owner review, 2026-12-08. Nothing here is wired up yet. Decided so far: **low-risk auto-merge**
(owner, 2026-12-08). Open questions are marked **[OPEN]**; the draft uses the suggested default until the owner answers.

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
| **Professor** | Teaches the owner one quant lesson a week, built on the project's own data and research (continues the Hawkes thread) | `docs/lessons/`, notebook | Change code or research results | Owner |

**[OPEN]** Add, drop or rename roles.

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
- **Board = Notion Sprint Board** (already exists). New fields: `Role`, `Risk`, `Next owner`. One row = one task = one branch = one PR.
- **Handoff between agents = the PR.** The author writes problem / change / evidence / limits; the Reviewer replies with
  findings; the author fixes on the same branch. No side channels.
- **Handoff between nights = `docs/handoff.md` "Last task"** (unchanged).
- **Owner channel:** Telegram for the nightly summary and alerts; the project chat for decisions (cards). **[OPEN]** confirm.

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

## 9. Schedule **[OPEN]** cadence and budget
Default: keep the current overnight slots (lead 23:12, work 23:28 + 00:28, debrief 01:22 Berlin), plus a 01:00 Reviewer pass
and a weekly Professor lesson (Sunday 23:40). The CariGaji window (02:00-16:00) and the owner's window (19:30-23:00) stay free.

## 10. Mac data **[OPEN]**
Proposal: a small launchd job pushes a daily read-only JSON snapshot (news counts, shadow ledger, paper status, collector
health; no keys, no raw DBs) to a private `data-snapshots` branch, so cloud roles can plan with real numbers.

## 11. Rollout (each slice its own PR)
1. Role files + `scripts/pr_risk.py` + LESSONS.md + AGENTS.md/CLAUDE.md update for low-risk auto-merge; regenerate `.github/agents`.
2. Rewrite the orchestrator runbook for the cloud only (drop the Mac/launch-date parts); point the scheduled tasks at it.
3. Add the Reviewer and Professor scheduled tasks.
4. Mac snapshot job (if approved).
5. After 2 weeks: review the scorecard together and adjust the tiers.
