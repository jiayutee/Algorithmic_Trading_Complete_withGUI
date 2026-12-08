# How to train your agent team

Agents don't learn between runs. Every run starts from zero and only knows what is **written down where it reads**.
"Training" means putting the right rule in the right place. There are six places, from broadest to narrowest:

| Lever | Where | Use it for | Example |
|---|---|---|---|
| 1. Project rules | `CLAUDE.md`, `AGENTS.md` | Rules every agent must follow, always | "Never claim an edge" |
| 2. Role prompt | `.claude/agents/<role>.md` | How one role thinks and what it owns | Reviewer: "fail the PR if tests don't fail without the change" |
| 3. Skills | `.claude/skills/<name>/SKILL.md` | A repeatable procedure, loaded only when needed | "How to write a pre-registration" |
| 4. Lessons | `docs/team/LESSONS.md` | Fresh corrections, before they become rules | "2026-12-10 · Engineer · run the touched tests on pandas 3 · PR #63" |
| 5. Review feedback | PR comments | Fixing one piece of work now | "This changes a pre-registered threshold, revert" |
| 6. Memory | project memory, `docs/handoff.md` | Facts and state, not rules | "Phase 10.0 needs 200 holdout events" |

## The loop (takes ~5 minutes a day)
1. **Read the debrief.** Skim what was merged and what was rejected.
2. **When something is wrong, say why in one sentence on the PR.** "Wrong" alone teaches nothing; the reason does.
3. **Ask: will this happen again?** If yes, have the agent add it to `LESSONS.md` (or say "add this as a lesson").
4. **Promote repeat lessons.** When the same lesson shows up 3 times, it moves into the role prompt (one role) or CLAUDE.md (all roles).
5. **Prune monthly.** Delete rules that no longer apply. Stale rules (like the old launch date) cost tokens and cause wrong behavior.

## Writing good rules
- **Say what to do, plus why.** "Use merge commits, because pre-registration history must stay visible" beats "no squash".
- **Make it checkable.** "Under 400 changed lines" works; "keep PRs small" doesn't.
- **One rule, one place.** If a rule is in two files they will drift; link instead of copying.
- **Put hard limits in code, not prose.** The live-trading guard and `scripts/pr_risk.py` work even when a prompt is ignored.
  Prompts steer behavior; code enforces it.
- **Short beats long.** A 40-line prompt that is all true beats a 300-line one that is half outdated.

## How to tell if it's working
Watch the weekly scorecard: rejected and reverted PRs should go down, and auto-merged ones should go up, without any revert.
If one role keeps failing, rewrite its prompt (lever 2) rather than adding more global rules (lever 1).
