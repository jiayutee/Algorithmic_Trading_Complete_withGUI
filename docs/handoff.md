# Handoff

Read this first. After every task, **overwrite the "Last task" block** (keep it under ~25 lines), then move the old block into the log below. Distinguish implemented, tested, merged and deployed. Plan and notebook: [CONTINUATION_PLAN.md](CONTINUATION_PLAN.md), [algotrader_notebook.html](algotrader_notebook.html).

## Last task — 2027-01-02 — Team lead debrief (night of 2027-01-01)
**Current task:** nightly debrief (facts from git + GitHub only; no Notion). The owner chose I12 and I8 as tonight's work.
**Auto-merged by the Reviewer pass (00:31 Berlin, LOW, docs only; CI "Run pytest (non-GUI)" green on each and on main with both):** [#105](https://github.com/jiayutee/Algorithmic_Trading_Complete_withGUI/pull/105) debrief 2027-01-01 with scorecard; [#106](https://github.com/jiayutee/Algorithmic_Trading_Complete_withGUI/pull/106) board plan 2027-01-01.
**Prepared, not merged, approved (CI green, no conflict). Owner merges:**
- [#108](https://github.com/jiayutee/Algorithmic_Trading_Complete_withGUI/pull/108) I8 (MEDIUM): when OpenBB returns no news without an error, the existing Yahoo backup is now used. Mocked tests only; live Yahoo is blocked in the cloud, so refresh BTCUSDT news once on the Mac after merging.
- [#102](https://github.com/jiayutee/Algorithmic_Trading_Complete_withGUI/pull/102) T11 S2b-1 (MEDIUM): "Live Chart (beta)" tab in Dash. Approval stands; stocks, FX and futures not checked on real data.
- [#99](https://github.com/jiayutee/Algorithmic_Trading_Complete_withGUI/pull/99) LESSONS (now two lines), written by the Reviewer chat, which does not merge its own PRs.
**Prepared, waiting for re-review, do not merge yet:**
- [#107](https://github.com/jiayutee/Algorithmic_Trading_Complete_withGUI/pull/107) I12 (MEDIUM): **the news leak is real**. On US stock/ETF daily bars, and on intervals missing from the bucket map (e.g. 4h), news published after the close landed on the bar that had already closed. Crypto 1m-1h and 1d: no leak. No effect on model results found so far: training, Dash and the paper runner load without news. The Reviewer found that the first version added a new leak on hourly stock bars (CHANGES NEEDED); the fix was pushed (974a536), CI is green, and the next Reviewer pass checks it.
**Known gap left by #107:** the direct Yahoo fallback (`core/yahoo_chart.py`) labels intraday bars in exchange-local time and the merge reads them as UTC; check it after #102 merges. Half days and monthly bars are also not handled (limits in the PR).
**Owner-merged tonight:** none.
**Problems / stuck:** no board row is `ready` for the next work session beyond finishing #107. PyQt5 is not pinned (I13): do not upgrade it on the Mac. T1 re-count NEEDS MAC; branch protection still off on the board (T10).
**Next steps:** owner merges #102, #108 and #99, then on the Mac: `git pull`, open AAPL in the new tab, refresh BTCUSDT news. Owner also picks the first UI slice (T7) and says "pin it" for I13. Reviewer: re-check #107.
**Related open issues:** BOARD T1, T7, T10, T11, I8, I12, I13.

## Log of earlier tasks (newest entries are at the bottom)

## Previous — 2027-01-01 — Team lead debrief (night of 2026-12-31) + weekly scorecard
**Current task:** nightly debrief and Friday scorecard (facts from git + GitHub only; no Notion).
**Tonight:** nothing merged, no new PR. Since the last entry the only merge was [#104](https://github.com/jiayutee/Algorithmic_Trading_Complete_withGUI/pull/104) (debrief 2026-12-29, auto-merged 2026-12-30); the two nights after it had no debrief PR.
**Prepared, not merged (CI "Run pytest (non-GUI)" green, no conflict). Owner merges both:**
- [#102](https://github.com/jiayutee/Algorithmic_Trading_Complete_withGUI/pull/102) T11 S2b-1 (MEDIUM): "Live Chart (beta)" tab in Dash. The Reviewer approved the current head 003245a (2026-12-30, still stands). Stocks, FX and futures were not checked on real data (Yahoo is blocked in the cloud).
- [#99](https://github.com/jiayutee/Algorithmic_Trading_Complete_withGUI/pull/99) LESSONS line, written by the Reviewer chat, which does not merge its own PRs.
**Scorecard (PRs #97-#104, opened 2026-12-25 → 12-31):**

| Role | Opened | Auto-merged | Owner-merged | Closed unmerged | Open |
|---|---|---|---|---|---|
| Lead | 4 | 4 (#97, #100, #101, #104) | 0 | 0 | 0 |
| Engineer | 1 | 0 | 0 | 0 | 1 (#102) |
| Researcher | 1 | 1 (#103) | 0 | 0 | 0 |
| Reviewer | 1 | 0 | 0 | 0 | 1 (#99) |
| Professor | 1 | 1 (#98) | 0 | 0 | 0 |
| **Total** | **8** | **6** | **0** | **0** | **2** |

Rejected 0, reverted 0. Opened earlier, owner-merged 2026-12-28: #70 and #94 (Engineer), #90 (Researcher). All 6 auto-merges were docs.
**Problems / stuck:** no board row has been `ready` since 2026-12-29, so the work session has been idle. PyQt5 is not pinned (I13): do not upgrade it on the Mac. T1 re-count NEEDS MAC; branch protection still off on the board (T10).
**Next steps:** owner merges #102 and #99, then on the Mac runs `git pull` and opens AAPL in the new tab; picks the first UI slice (T7); says "pin it" for I13. Lead brief: I12 (confirm the same-bar news leak in code) and I8 need no owner decision to start; plan them if nothing else is `ready`.
**Related open issues:** BOARD T1, T7, T10, T11, I8, I12, I13.

## Previous — 2026-12-29 — Team lead debrief (night of 2026-12-28)
**Current task:** nightly debrief (facts from git, GitHub and the team's threads; no Notion).
**Auto-merged by the Reviewer pass (00:33 Berlin, LOW, docs only; CI "Run pytest (non-GUI)" green on each and on main with all four):**
- [#103](https://github.com/jiayutee/Algorithmic_Trading_Complete_withGUI/pull/103) T2 slice 3: teaching doc [kyle_lambda_explained.md](kyle_lambda_explained.md), checked against the result JSON. **This completes T2 (Phase 10.1).** Verdict unchanged: MOSTLY PERMANENT, not an edge or a signal. The optional sentiment control was never run (needs the Mac news store).
- [#98](https://github.com/jiayutee/Algorithmic_Trading_Complete_withGUI/pull/98) Hawkes lesson 3 record; [#101](https://github.com/jiayutee/Algorithmic_Trading_Complete_withGUI/pull/101) board plan 2026-12-28; [#100](https://github.com/jiayutee/Algorithmic_Trading_Complete_withGUI/pull/100) debrief 2026-12-28.
**Prepared, not merged (CI green, no conflict). Owner merges both:**
- [#102](https://github.com/jiayutee/Algorithmic_Trading_Complete_withGUI/pull/102) T11 S2b-1 (MEDIUM): "Live Chart (beta)" tab in Dash on the stream hub, market-hours badge, UTC bars. Plotly stays the default. BTCUSDT was seen updating live in a browser in the cloud; stocks, FX and futures were NOT checked on real data (Yahoo is blocked there). The Reviewer approved the previous head; one later commit (003245a, last candle ends on the official close) has not been re-reviewed.
- [#99](https://github.com/jiayutee/Algorithmic_Trading_Complete_withGUI/pull/99) LESSONS line, open since 2026-12-28 (written by the Reviewer chat, which does not merge its own PRs).
**Owner-merged tonight:** none.
**Problems / stuck:** no board row is `ready` now, so the next work session has nothing to start until #102 merges or the owner unblocks a row. PyQt5 is still not pinned (I13): do not upgrade or reinstall it on the Mac. T1 re-count (due ~2026-12-20) NEEDS MAC; branch protection on main still off on the board (T10).
**Next steps:** owner merges #102, then on the Mac runs `git pull` and opens AAPL in the new tab; next slice is the desktop view of the chart (S2b-2). Owner: say "pin it" for I13, merge #99, pick the first UI slice (T7). Mac: T1 re-count, AI research eval.
**Related open issues:** BOARD T1, T7, T10, T11, I13.

## Previous — 2026-12-28 — Team lead debrief (night of 2026-12-27)
**Current task:** nightly debrief (facts from git, GitHub and the owner's thread messages; no Notion). The nights of 12-25 and 12-26 had no debrief PR; the only merge in between was [#97](https://github.com/jiayutee/Algorithmic_Trading_Complete_withGUI/pull/97) (debrief 2026-12-25, auto-merged 2026-12-26).
**Owner-merged tonight (on the owner's word, 00:31-00:32 Berlin; CI "Run pytest (non-GUI)" green on each PR and on main with all three):**
- [#70](https://github.com/jiayutee/Algorithmic_Trading_Complete_withGUI/pull/70) T11 S2a stream hub (MEDIUM): implemented and unit-tested. No UI uses it yet and it has not run on live feeds.
- [#90](https://github.com/jiayutee/Algorithmic_Trading_Complete_withGUI/pull/90) T2 slice 2 (HIGH, research): Kyle's lambda real-data run, verdict MOSTLY PERMANENT ([results](PHASE_10_1_RESULTS.md)). Not an edge or a signal. The sentiment control was not run (needs the Mac news store).
- [#94](https://github.com/jiayutee/Algorithmic_Trading_Complete_withGUI/pull/94) I11 (MEDIUM): the Phase 9.2 harness works on scikit-learn 1.10; same pre-registered L2 model.
Merged, not deployed: the Mac checkout needs a `git pull`.
**Auto-merged tonight:** none.
**Prepared, not merged (CI green on both, LOW, docs only):**
- [#98](https://github.com/jiayutee/Algorithmic_Trading_Complete_withGUI/pull/98) Hawkes lesson 3 record: the Reviewer asked for three small fixes; they were pushed right after (45cc2d8) and wait for a re-check by the next Reviewer pass.
- [#99](https://github.com/jiayutee/Algorithmic_Trading_Complete_withGUI/pull/99) LESSONS line (update every copy of a status). Written by the Reviewer chat, which does not merge its own PRs, so the **owner merges**.
**Side effect of #90:** the research loop and older experiments now also read Binance klines from the public mirror host.
**Problems / stuck:** newest PyQt5 crashed on start in the cloud container and is not pinned (new row I13; not checked on the Mac). Until decided, do not upgrade or reinstall PyQt5 there. T1 re-count (due ~2026-12-20) NEEDS MAC; branch protection on main still off on the board (T10).
**Next steps:** T2 slice 3 (`docs/kyle_lambda_explained.md`) and T11 S2b (chart page) are unblocked and `ready` for the next lead brief. Owner: say "pin it" for I13, merge #99, pick the first UI slice (T7). Mac: `git pull`, T1 re-count, AI research eval.
**Also:** since tonight each scheduled team task reuses one permanent chat (owner's request).
**Related open issues:** BOARD T1, T2, T7, T10, T11, I13.

## Previous — 2026-12-25 — Team lead debrief (night of 2026-12-24)
**Current task:** nightly debrief + weekly scorecard (facts from git + GitHub only; no Notion).
**Auto-merged by the Reviewer pass (00:29 Berlin, LOW, CI "Run pytest (non-GUI)" green on it and on main after the merge):** [#96](https://github.com/jiayutee/Algorithmic_Trading_Complete_withGUI/pull/96) debrief 2026-12-24. Docs only; no production code merged tonight.
**No new work tonight:** no board row was `ready`, so the lead brief planned nothing and the work session opened no PR.
**Prepared, not merged (heads unchanged, CI green, Reviewer APPROVE stands, they merge cleanly together; the Reviewer did not re-run tests tonight because nothing changed). Owner merges all three:**
- [#94](https://github.com/jiayutee/Algorithmic_Trading_Complete_withGUI/pull/94) I11 (MEDIUM): the Phase 9.2 harness works on scikit-learn 1.10; same pre-registered L2 model.
- [#90](https://github.com/jiayutee/Algorithmic_Trading_Complete_withGUI/pull/90) T2 slice 2 (HIGH, research): Kyle's lambda real-data run, verdict MOSTLY PERMANENT (numbers and limits in the 2026-12-22 entry below). Risk Officer section APPROVE. Not an edge or a signal.
- [#70](https://github.com/jiayutee/Algorithmic_Trading_Complete_withGUI/pull/70) T11 S2a stream hub (MEDIUM): not used by any UI, not run on live feeds.
**Scorecard (PRs #73-#96, opened 2026-12-11 → 12-24; two weeks, because no debrief ran on Friday 12-18):**

| Role | Opened | Auto-merged | Owner-merged | Closed unmerged | Open |
|---|---|---|---|---|---|
| Lead | 11 | 10 | 0 | 1 (#86, superseded) | 0 |
| Engineer | 2 | 1 (#95) | 0 | 0 | 1 (#94) |
| Researcher | 2 | 0 | 1 (#79) | 0 | 1 (#90) |
| Reviewer | 2 | 2 (#81, #91) | 0 | 0 | 0 |
| Professor | 2 | 2 (#80, #85) | 0 | 0 | 0 |
| Owner-led threads | 5 | 3 (#75, #76, #88) | 2 (#84, #87) | 0 | 0 |
| **Total** | **24** | **18** | **3** | **1** | **2** |

Rejected on merit 0, reverted 0. From the earlier period: #65 (Researcher) owner-merged 2026-12-13, #70 (Engineer) still open. 17 of the 18 auto-merges were docs; #95 was tests.
**Problems / stuck:** the team is idle until the owner acts. #70 (since 2026-12-10), #90 (since 2026-12-21) and #94 (since 2026-12-23) wait for a merge; T1 re-count (due ~2026-12-20) NEEDS MAC; branch protection on main still off on the board (T10). The I10 row stays until #94 merges.
**Next steps:** owner decides #94, #90, #70 (unblocks T2 slice 3 and T11 S2b) and picks the first UI slice (T7). Mac: `git pull`, T1 re-count, AI research eval.
**Related open issues:** BOARD T1, T2, T7, T10, T11, I10, I11.

## Previous — 2026-12-24 — Team lead debrief (night of 2026-12-23)
**Current task:** nightly debrief (facts from git + GitHub only; no Notion).
**Auto-merged by the Reviewer pass (00:35 Berlin, LOW, CI "Run pytest (non-GUI)" green on each and on main after the merges):**
- [#95](https://github.com/jiayutee/Algorithmic_Trading_Complete_withGUI/pull/95) I10: 7 tests for the desktop chart render and `DataLoadWorker`, plus a shared Qt fixture in `tests/conftest.py`. Tests only, no production code. CI has no Qt and skips them; the Engineer and the Reviewer ran them in containers with Qt. Not run on the Mac. They do not explain the T5 freeze.
- [#93](https://github.com/jiayutee/Algorithmic_Trading_Complete_withGUI/pull/93) debrief 2026-12-23 (docs).
**Prepared, not merged (CI green, mergeable, Reviewer APPROVE; the Reviewer ran the non-GUI suite on all open PRs merged together with main: pass). Owner merges all three:**
- [#94](https://github.com/jiayutee/Algorithmic_Trading_Complete_withGUI/pull/94) I11 (MEDIUM, opened tonight): the Phase 9.2 harness works on scikit-learn 1.10, which removed the `penalty` argument. Same pre-registered L2 model; one argument dropped.
- [#90](https://github.com/jiayutee/Algorithmic_Trading_Complete_withGUI/pull/90) T2 slice 2 (HIGH, research): Kyle's lambda real-data run, verdict MOSTLY PERMANENT (numbers and limits in the 2026-12-22 entry below). Head unchanged; Risk Officer section APPROVE. Not an edge or a signal.
- [#70](https://github.com/jiayutee/Algorithmic_Trading_Complete_withGUI/pull/70) T11 S2a stream hub (MEDIUM): head unchanged; not used by any UI, not run on live feeds.
**No board-plan PR tonight.**
**Problems / stuck:** the I10 board row stays (marked done below the table) until #94 merges, to avoid a conflict. #70 (since 2026-12-10) and #90 (since 2026-12-21) wait on the owner, which stalls T11 S2b and T2 slice 3. T1 event re-count was due ~2026-12-20 and NEEDS MAC. Branch protection on main still off on the board (T10). The Engineer reports that the newest PyQt5 wheels (5.15.12 with Qt 5.15.19) crash on start in the cloud container; 5.15.11 with Qt 5.15.18 works, and `requirements.txt` does not pin PyQt5.
**Next steps:** owner decides #94, #90 and #70; then T2 slice 3 (`docs/kyle_lambda_explained.md`) and T11 S2b (chart page). On the Mac: `git pull` (#84 and #87 are merged, not deployed), T1 re-count, AI research eval.
**Related open issues:** BOARD T1, T2, T5, T10, T11, I11.

## Previous — 2026-12-23 — Team lead debrief (night of 2026-12-22)
**Current task:** nightly debrief (facts from git + GitHub only; no Notion).
**Auto-merged by the Reviewer pass (00:30 Berlin, LOW, CI "Run pytest (non-GUI)" green on each and on main after the merges):** [#92](https://github.com/jiayutee/Algorithmic_Trading_Complete_withGUI/pull/92) debrief 2026-12-22; [#91](https://github.com/jiayutee/Algorithmic_Trading_Complete_withGUI/pull/91) LESSONS line: docs PRs should not name key or live-trading variables. Docs only; no production code merged tonight.
**No new PR was opened tonight:** no board-plan PR and no work-session PR.
**Prepared, not merged (heads unchanged, CI green, mergeable; Reviewer re-checked both tonight, APPROVE stands, and they merge cleanly together with main):**
- [#90](https://github.com/jiayutee/Algorithmic_Trading_Complete_withGUI/pull/90) T2 slice 2 (HIGH, research): the one pre-registered real-data run of Kyle's lambda, verdict MOSTLY PERMANENT (numbers and limits in the 2026-12-22 entry below). Risk Officer section APPROVE. **Owner merges.** Not an edge or a signal.
- [#70](https://github.com/jiayutee/Algorithmic_Trading_Complete_withGUI/pull/70) T11 S2a stream hub (MEDIUM): not used by any UI, not run on live feeds. **Owner merges.**
**Problems / stuck:** both code PRs wait on the owner (#70 since 2026-12-10, #90 since 2026-12-21), which stalls T2 slice 3 and T11 S2b. T1 event re-count was due ~2026-12-20 and NEEDS MAC. Branch protection on main still off on the board (T10). Copilot review out of quota.
**Next steps:** owner decides #90 and #70; then T2 slice 3 (`docs/kyle_lambda_explained.md`) and T11 S2b (chart page). On the Mac: `git pull` (#84 and #87 are merged, not deployed), T1 re-count, AI research eval. Not blocked and free to pick up: I10 and I11 (both LOW).
**Related open issues:** BOARD T1, T2, T10, T11, I10, I11.

## Previous — 2026-12-22 — Team lead debrief (night of 2026-12-21)
**Current task:** nightly debrief (facts from git + GitHub only; no Notion).
**Auto-merged by the Reviewer pass (00:31 Berlin, LOW, CI "Run pytest (non-GUI)" green on each):** [#89](https://github.com/jiayutee/Algorithmic_Trading_Complete_withGUI/pull/89) board plan 2026-12-21 (T2 slice 2); [#88](https://github.com/jiayutee/Algorithmic_Trading_Complete_withGUI/pull/88) Hawkes lesson 3 question log. Docs only; no production code merged tonight.
**Owner-merged earlier on 2026-12-21 (CI green on each):** [#79](https://github.com/jiayutee/Algorithmic_Trading_Complete_withGUI/pull/79) T2 slice 1 + amendment A1, [#84](https://github.com/jiayutee/Algorithmic_Trading_Complete_withGUI/pull/84) and [#87](https://github.com/jiayutee/Algorithmic_Trading_Complete_withGUI/pull/87) AI research guard rails and follow-up. Merged, not deployed: the Mac checkout still needs a `git pull`.
**Prepared, not merged (CI green on each):**
- [#90](https://github.com/jiayutee/Algorithmic_Trading_Complete_withGUI/pull/90) T2 slice 2 (HIGH, research): the one pre-registered real-data run of Kyle's lambda. Verdict MOSTLY PERMANENT: holdout lambda 1.04 bp per 1% of normal hourly turnover [0.97, 1.13], permanence ratio pi 1.06 [0.88, 1.23]. Reviewer reproduced every number; Reviewer and Risk Officer sections APPROVE. **Owner merges.** Not an edge or a signal; one venue, one two-year regime; lambda fell from 1.94 (fit) to 1.04 (holdout), cause not studied; sentiment control not run (needs the Mac news store).
- [#70](https://github.com/jiayutee/Algorithmic_Trading_Complete_withGUI/pull/70) T11 S2a stream hub (MEDIUM): unchanged since 2026-12-12, still merges cleanly with main, APPROVE stands. **Owner merges.**
- [#91](https://github.com/jiayutee/Algorithmic_Trading_Complete_withGUI/pull/91) [LOW] LESSONS line: docs PRs should not name key or live-trading variables (written by the Reviewer, so not self-merged). Auto-merged 2026-12-23.
**Closed unmerged:** [#86](https://github.com/jiayutee/Algorithmic_Trading_Complete_withGUI/pull/86) debrief 2026-12-21, superseded (went stale and conflicted); its #85 DONE line and T1 note are carried over here.
**Note for after #90 merges:** `fetch_klines` is shared with the research loop and older experiments, so they will also read Binance klines from the public mirror host.
**Problems / stuck:** #70 has waited on the owner since 2026-12-10, which stalls T11 S2b. T1 event re-count was due ~2026-12-20 and NEEDS MAC. Branch protection on main still off on the board (T10). Copilot review out of quota. Two long-reported gaps are now board rows: I11 (two `tests/test_experiments_9_2.py` failures in the cloud) and I12 (news inside a bar attached to that bar).
**Next steps:** owner decides #90 and #70; then T2 slice 3 (`docs/kyle_lambda_explained.md`) and T11 S2b (chart page); T1 re-count and the AI research eval on the Mac.
**Related open issues:** BOARD T1, T2, T10, T11, I11, I12.

## Previous — 2026-12-21 — AI research follow-up (owner thread)
**Current task:** Reviewer nits on PR #84 plus an owner-approved UI line. PR #84 (Dexter-inspired guard rails) was owner-merged 2026-12-21 (fb6146d).
**Implemented + unit-tested (owner-merged 2026-12-21 as PR #87; not deployed to the Mac checkout):**
- `core/ai_research.py`: both caches (research notes, chart readings) drop expired entries on write and keep at most `CACHE_MAX_ENTRIES` (500); the hourly call budget check-and-reserve now runs under a `threading.Lock` (Dash callbacks run on threads).
- `dash_app/news_context.py`: when the self-check flags an answer, the AI research note and the model-reading block show "Self-check: number(s) not in the supplied text: ... Confidence capped at 50%".
**Tested:** `tests/test_ai_research.py` + `tests/test_news_context.py` 49 passed in the cloud container (new: cache cap, 20-thread budget test, UI line shown/hidden). Full suite on CI.
**Problems / stuck:** none. Eval (`python -m core.ai_research eval`) still not run against the live model.
**Next steps:** owner merges; `git pull` in the Mac checkout to use it; run the eval once on the Mac.
**Related open issues:** none on BOARD.

## Previous — 2026-12-20 — Borrow Dexter ideas into AI research (owner thread)
**Current task:** owner asked whether "Dexter" ([virattt/dexter](https://github.com/virattt/dexter), MIT, TypeScript LLM research agent) was integrated (it was not), approved borrowing ideas only. No Dexter code copied, so no THIRD_PARTY_LICENSES row.
**Implemented + unit-tested (owner-merged 2026-12-21 as PR #84, fb6146d; not deployed to the Mac checkout):** `core/ai_research.py` guard rails, all free (no new keys or paid services):
- JSONL audit of every Groq call: `logs/ai_research/YYYY-MM-DD.jsonl` (`AI_RESEARCH_LOG_DIR`, off: `AI_RESEARCH_AUDIT=0`).
- Hourly call budget `AI_RESEARCH_MAX_CALLS_PER_HOUR` (default 60) and a 1 h cache so identical research requests are not re-sent.
- Deterministic self-check: numbers in the model's answer that are not in the input are flagged; confidence capped at 0.5, so such a reading never colours a Market Context event (threshold 0.6).
- Fixed eval set `training_ground/ai_research_eval.json` (12 headlines, agreed answers) + `python -m core.ai_research eval` (needs free `GROQ_API_KEY`; reports accuracy and false directional calls).
**Tested:** `tests/test_ai_research.py` 24 passed in the cloud container. Full suite not run here (container lacks backtrader etc.); CI decides.
**Problems / stuck:** eval not yet run against the live model (no key in the cloud). Eval answers are a 12-item sanity check, not a performance claim.
**Next steps:** owner reviews/merges the PR; run `python -m core.ai_research eval` once on the Mac and record the score.
**Related open issues:** none on BOARD.

## Previous — 2026-12-15 — Team lead debrief (night of 2026-12-14)
**Current task:** nightly debrief (facts from git + GitHub only; no Notion).
**Auto-merged by the Reviewer pass (00:29 Berlin, LOW, CI "Run pytest (non-GUI)" green on each):** [#81](https://github.com/jiayutee/Algorithmic_Trading_Complete_withGUI/pull/81) LESSONS line: leave shared BOARD rows to the nightly lead; [#82](https://github.com/jiayutee/Algorithmic_Trading_Complete_withGUI/pull/82) debrief 2026-12-14; [#75](https://github.com/jiayutee/Algorithmic_Trading_Complete_withGUI/pull/75) T11 plan status + improvements list (`docs/proposals/unified_market_data.md` §6). Docs only; no production code merged tonight.
**Prepared, not merged (CI green on each):**
- [#79](https://github.com/jiayutee/Algorithmic_Trading_Complete_withGUI/pull/79) T2 slice 1: Kyle's lambda synthetic harness (MEDIUM, research). Reviewer re-check of 5efabf2: APPROVE stands (only a merge of main since). **Owner merges** and decides the pi-bias prereg amendment (drop dD from the 24 h regression, or report both with dD-free primary) before slice 2.
- [#70](https://github.com/jiayutee/Algorithmic_Trading_Complete_withGUI/pull/70) T11 S2a stream hub (MEDIUM): unchanged since 2026-12-12, APPROVE stands. **Owner merges.**
**No lead brief PR and no new work-session PR tonight** (both code rows wait on the owner).
**Problems / stuck:** two MEDIUM PRs have waited on the owner since 2026-12-10/13, which stalls T2 slice 2 and T11 S2b. Branch protection on main still off (T10). Copilot review out of quota. `tests/test_experiments_9_2.py` local failures and the I9 finding are still not board rows.
**Next steps:** owner decides #79 (+ pi amendment) and #70; then T2 slice 2 (real run on data-api.binance.vision) and T11 S2b (chart page incl. §6 improvements 1–2).
**Related open issues:** BOARD T2, T10, T11.

## Previous — 2026-12-14 — Team lead debrief (night of 2026-12-13)
**Current task:** nightly debrief (facts from git + GitHub only; no Notion).
**Auto-merged by the Reviewer pass (00:30 Berlin, LOW, CI "Run pytest (non-GUI)" green on each):** [#78](https://github.com/jiayutee/Algorithmic_Trading_Complete_withGUI/pull/78) board plan 2026-12-13; [#80](https://github.com/jiayutee/Algorithmic_Trading_Complete_withGUI/pull/80) Hawkes lesson review sheet; [#76](https://github.com/jiayutee/Algorithmic_Trading_Complete_withGUI/pull/76) design review #3 (T7 slice menu) in repo; [#77](https://github.com/jiayutee/Algorithmic_Trading_Complete_withGUI/pull/77) debrief 2026-12-13. Docs only; no production code merged tonight.
**Prepared, not merged (CI green on each):**
- [#79](https://github.com/jiayutee/Algorithmic_Trading_Complete_withGUI/pull/79) T2 slice 1: Kyle's lambda synthetic harness (`core/kyle_lambda.py`, 22 tests; MEDIUM by `pr_risk.py`, research). Reviewer APPROVE. **Owner merges.** Synthetic only, no real-data number. **Owner decision before slice 2:** the dD bounce term in the 24 h regression biases pi down (planted 0.5 reads ~0.25, flips the verdict); PR proposes a dated prereg amendment (Reviewer: drop dD from the 24 h regression, or report both with dD-free as primary).
- [#75](https://github.com/jiayutee/Algorithmic_Trading_Complete_withGUI/pull/75) T11 plan status + improvements list (LOW, docs). Reviewer APPROVE but not merged: BOARD conflict with #77; main merged into the branch afterwards (60f3962), now mergeable. Next Reviewer pass may merge.
- [#81](https://github.com/jiayutee/Algorithmic_Trading_Complete_withGUI/pull/81) [LOW] LESSONS line: leave shared BOARD rows to the nightly lead (written by the Reviewer, so not self-merged). Awaits next Reviewer pass.
- [#70](https://github.com/jiayutee/Algorithmic_Trading_Complete_withGUI/pull/70) T11 S2a stream hub (MEDIUM): unchanged, APPROVE stands. **Owner merges.**
**Problems / stuck:** BOARD edits in task/owner-thread PRs keep conflicting with lead PRs (third time; #81 proposes the rule). Branch protection on main still off (T10). Copilot review out of quota. `tests/test_experiments_9_2.py` local failures still not a board row.
**Next steps:** owner decides #79 (+ pi amendment) and #70; then T2 slice 2 (real run on data-api.binance.vision) and T11 S2b (chart page).
**Related open issues:** BOARD T2, T10, T11; I9 finding (news inside a bar attached to that bar) still not a board row.

## Previous — 2026-12-13 — Team lead debrief (night of 2026-12-12)
**Current task:** nightly debrief (facts from git + GitHub only; no Notion).
**Auto-merged by the Reviewer pass (00:29 Berlin, LOW, CI "Run pytest (non-GUI)" green):** [#74](https://github.com/jiayutee/Algorithmic_Trading_Complete_withGUI/pull/74) debrief 2026-12-12 (docs only).
**Owner-merged (00:48 Berlin):** [#65](https://github.com/jiayutee/Algorithmic_Trading_Complete_withGUI/pull/65) T2 Kyle's lambda pre-registration (HIGH, CI green, Reviewer APPROVE). Pre-registration only: no estimator code and no result yet.
**Prepared, not merged (CI green on each):**
- [#70](https://github.com/jiayutee/Algorithmic_Trading_Complete_withGUI/pull/70) T11 S2a local market-data stream hub (MEDIUM). Engineer merged main into the branch (bebeae6), BOARD conflict gone, now mergeable; Reviewer re-check: APPROVE stands. **Owner merges.** Not used by any UI, not run on live feeds.
- [#75](https://github.com/jiayutee/Algorithmic_Trading_Complete_withGUI/pull/75) T11 plan status + improvements list (docs, from an owner thread). Awaits review.
- [#76](https://github.com/jiayutee/Algorithmic_Trading_Complete_withGUI/pull/76) [LOW] design review #3 (T7 slice menu) in repo (docs, from an owner thread). Awaits Reviewer pass.
**No lead brief PR tonight.** The #70 conflict fix was the only work-session output.
**Problems / stuck:** Engineer reports 2 failures in `tests/test_experiments_9_2.py` that also fail on main (local run; CI job green), not yet a board row. Branch protection on main still off (T10). Copilot review out of quota.
**Next steps:** owner decides #70; Researcher starts T2 slice 1 (synthetic harness); after #70 merges, T11 S2b (chart page).
**Related open issues:** BOARD T2, T10, T11; I9 finding (news inside a bar attached to that bar) still not a board row.

## Previous — 2026-12-12 — Team lead debrief (night of 2026-12-11)
**Current task:** nightly debrief (facts from git + GitHub only; no Notion).
**Auto-merged by the Reviewer pass (00:29 Berlin, LOW, CI "Run pytest (non-GUI)" green):** [#73](https://github.com/jiayutee/Algorithmic_Trading_Complete_withGUI/pull/73) debrief 2026-12-11 (docs only). No production code merged tonight.
**Prepared, not merged:**
- [#65](https://github.com/jiayutee/Algorithmic_Trading_Complete_withGUI/pull/65) T2 Kyle's lambda pre-registration (HIGH). Researcher merged main into the branch (95a769a) to clear the BOARD conflict; CI green, now mergeable. Reviewer APPROVE stands. **Owner merges.**
- [#70](https://github.com/jiayutee/Algorithmic_Trading_Complete_withGUI/pull/70) T11 S2a local market-data stream hub (MEDIUM). Reviewer APPROVE stands, but the branch **still conflicts with main in `docs/team/BOARD.md`**; head 93ee47d unchanged, CI green on that head. Engineer merges main next session; then **owner merges**. Not used by any UI, not run on live feeds.
**No lead brief PR and no new work PR tonight.**
**Problems / stuck:** both code PRs have waited on the owner since 2026-12-09/10; BOARD edits in task PRs keep causing conflicts with the debrief PRs. Branch protection on main still off (T10). Copilot review out of quota.
**Next steps:** owner decides #65 and #70; Engineer resolves the #70 conflict; then T11 S2b (chart page).
**Related open issues:** BOARD T1, T2, T10, T11; I9 finding (news inside a bar attached to that bar) still not a board row.

## Previous — 2026-12-11 — Team lead debrief (night of 2026-12-10)
**Current task:** nightly debrief (facts from git + GitHub only; no Notion).
**Auto-merged by the Reviewer pass (00:30 Berlin, LOW, CI "Run pytest (non-GUI)" green on each):** [#68](https://github.com/jiayutee/Algorithmic_Trading_Complete_withGUI/pull/68) board plan 2026-12-09; [#72](https://github.com/jiayutee/Algorithmic_Trading_Complete_withGUI/pull/72) debrief 2026-12-10; [#71](https://github.com/jiayutee/Algorithmic_Trading_Complete_withGUI/pull/71) LESSONS line (lock shared state across asyncio threads). Docs only; no production code merged tonight.
**Prepared, not merged (CI green):**
- [#70](https://github.com/jiayutee/Algorithmic_Trading_Complete_withGUI/pull/70) T11 S2a local market-data stream hub (MEDIUM). Engineer pushed 93ee47d (RLock around hub state, network calls outside it, poll loop survives a bad tick, `start()` timeout). Reviewer re-check: APPROVE. **Owner merges.** Not used by any UI, not run on live feeds.
- [#65](https://github.com/jiayutee/Algorithmic_Trading_Complete_withGUI/pull/65) T2 Kyle's lambda pre-registration (HIGH). Reviewer APPROVE since 2026-12-09. **Owner merges.**
**No lead brief PR tonight** (no `team/lead-20261210` branch); the work session still finished the #70 fixes from the board.
**Problems / stuck:** #71 was written in a Reviewer thread and merged by the Reviewer pass after its own APPROVE; the rule says the Reviewer never reviews its own work, so the owner should confirm that is fine for LESSONS lines. Copilot review out of quota. Branch protection on main still off (T10).
**Weekly scorecard (2026-12-08 → 12-11, PRs #61-#72):** opened 12; auto-merged 4 (#69 Engineer; #68, #72 Lead; #71 Reviewer); owner-merged 5 (#61, #62, #63, #64, #66 owner-led threads); closed unmerged 1 (#67 Lead, superseded, not rejected on merit); reverted 0; open 2 (#65 Researcher, #70 Engineer), both approved and waiting on the owner.
**Next steps:** owner decides #70 and #65; then T11 S2b (chart page) is next for the Engineer; lead brief should branch from main.
**Related open issues:** BOARD T1, T2, T10, T11; I9 finding (news inside a bar attached to that bar) still not a board row.

## Previous — 2026-12-10 — Team lead debrief (night of 2026-12-09)
**Current task:** nightly debrief (facts from git + GitHub only; no Notion).
**Merged tonight:** [#69](https://github.com/jiayutee/Algorithmic_Trading_Complete_withGUI/pull/69) I9: 16 network-free tests for tz-naive news merge + `interval_to_pandas_freq` (LOW, tests only). Auto-merged by the Reviewer pass at 00:30 Berlin, CI "Run pytest (non-GUI)" green. First LOW auto-merge of the agent team. No production code changed.
**Prepared, not merged (CI green on each):**
- [#70](https://github.com/jiayutee/Algorithmic_Trading_Complete_withGUI/pull/70) T11 S2a local market-data stream hub (MEDIUM, owner merges). Reviewer: CHANGES NEEDED: hub state shared across event-loop and worker threads without a lock, and one failing tick ends the poll loop (all charts lose their feed); plus `start()` timeout handling. Engineer to fix next session. Not used by any UI, not run on live feeds.
- [#65](https://github.com/jiayutee/Algorithmic_Trading_Complete_withGUI/pull/65) T2 Kyle's lambda pre-registration (HIGH). Reviewer re-check: APPROVE (all 5 items fixed). Waits on the owner.
- [#68](https://github.com/jiayutee/Algorithmic_Trading_Complete_withGUI/pull/68) board plan 2026-12-09 + last night's debrief (LOW). Reviewer asked for fixes; author pushed them at 00:30; needs a Reviewer re-check, then may auto-merge. This PR is stacked on it.
- [#71](https://github.com/jiayutee/Algorithmic_Trading_Complete_withGUI/pull/71) LESSONS line from the #70 review (LOW, Reviewer-authored, so the Reviewer won't merge it; owner or next pass).
**Closed unmerged:** [#67](https://github.com/jiayutee/Algorithmic_Trading_Complete_withGUI/pull/67) debrief 2026-12-09, superseded by #68 (conflicted with main after #61 merged).
**Problems / stuck:** stacked docs PRs (#67 → #68 → this one) keep conflicting on handoff/BOARD; the brief and debrief should branch from main once #68 merges. Copilot review is out of quota (only the Reviewer agent reviews). Branch protection on main still off (T10).
**Next steps:** Engineer fixes #70 (lock + try/except + test); Reviewer re-checks #68; owner decides #65.
**Related open issues:** BOARD T1, T2, T10, T11; I9 found that news inside a bar is attached to that bar (leaks if used at bar open) — not yet a board row.

## Previous — 2026-12-09 — Team lead debrief (night of 2026-12-08)
**Current task:** nightly debrief of the first night of the agent team (facts from git + GitHub only; no Notion).
**Merged tonight (all by the owner, CI "Run pytest (non-GUI)" green on each):** [#62](https://github.com/jiayutee/Algorithmic_Trading_Complete_withGUI/pull/62) agent team roles/risk tiers/file board (MEDIUM);
[#63](https://github.com/jiayutee/Algorithmic_Trading_Complete_withGUI/pull/63) handoff (LOW); [#66](https://github.com/jiayutee/Algorithmic_Trading_Complete_withGUI/pull/66) board: obsolete issues closed (LOW);
[#64](https://github.com/jiayutee/Algorithmic_Trading_Complete_withGUI/pull/64) T11 slice S1 `core/market_data` + binance_vision crypto fallback (merged, not used by any UI yet, not run against live feeds).
No LOW PR was auto-merged by the Reviewer tonight.
**Open, waiting on the owner (HIGH tier, owner merges):**
- [#65](https://github.com/jiayutee/Algorithmic_Trading_Complete_withGUI/pull/65) T2 Kyle's lambda pre-registration (draft). Reviewer: CHANGES NEEDED (5 items); Researcher pushed fixes in 1f6a212; CI green. Needs a Reviewer re-check, then the owner.
- [#61](https://github.com/jiayutee/Algorithmic_Trading_Complete_withGUI/pull/61) Phase 10.0 review + amendment + fit-set kernel. Reviewer + Risk Officer: APPROVE; main re-merged at 23:30 (301fac8), no conflict, CI green. Owner merged it later on 2026-12-09 (2ef75bd).
**Problems / stuck:** the work session reported it ran in an environment where both binance.vision hosts were refused (the Default env allows them), so check the project's cloud environment is still "Default". Branch protection on main still off (T10).
**Next steps:** Reviewer re-checks #65; owner decides #61; lead brief picks T11 S2 (stream hub + chart page) or I9 (small LOW test task, good first auto-merge).
**Related open issues:** BOARD T1, T2, T10, T11; I3 blocks T1.

## Previous — 2026-12-08 — Unified market data (T11): Phase 0 proposal + slice S1
**Current task:** one market data provider for all asset classes with fallbacks, replacing laggy/not-live charts. Plan: `docs/proposals/unified_market_data.md` (owner OK'd 2026-12-08: "S1 on free data").
**Finished (implemented + tested, NOT merged, NOT used by any UI yet):** `core/market_data/` = models (Bar, Quote, BarsResult, QuoteResult), provider contract, `MarketData` registry (ordered fallback chain per asset kind; per-provider circuit breaker reusing `news_health.SourceHealthRegistry`; empty answers don't open the circuit; stale crypto quotes >60 s fall through; every step recorded in `attempts`), aggregator (any interval incl. 45m/3h/2d, epoch/Monday-aligned buckets, trade->bar builder that never rewrites closed bars), providers Binance (kline cache + ticker) and Yahoo (chart API; futures flagged delayed). Default chains: crypto binance -> binance_vision (data-api.binance.vision mirror; api.binance.com gives 451 from cloud) -> yahoo; stock/etf/index/fx/future yahoo.
**Repo links (owner, later 2026-12-08):** Wickline (MIT, Electron + lightweight-charts) = best code reference; DegenView (GPL, Rust) = run standalone only; open-source-tradingview (AGPL, curl|sh installer) and OpenCharts (MIT, early) = reference only. Plan unchanged.
**Tests:** `tests/test_market_data.py` 43 passed (network-free). Full suite in cloud (py3.13, CI deps): 1839 passed, 13 skipped.
**Problems / stuck:** Yahoo frames stay exchange-local time (BarsResult.index_tz says so); UTC normalisation comes with the hub. Not run against live Binance/Yahoo (cloud blocks them) — check on the Mac: `python -c "from core.market_data import default_market_data as d; print(d().get_quote('BTCUSDT'))"`.
**Next steps:** S2 = local stream hub + shared lightweight-charts page (vendored, attribution kept), Dash beta tab + desktop view behind a setting.
**Related open issues:** PR #61 awaits owner; board T5 (desktop chart freeze, same root cause as the temp-file redraw).

## Previous — 2026-12-08 — Phase 10.0 review, dated amendment and code fix (PR #61, merged 2026-12-09)
**Current task:** Phase 10.0 news diffusion. PR #61 = post-merge review of the pre-registration (PR #56) + the owner-approved dated amendment 2026-12-07 + matching code.
**Finished (implemented, tested, not merged):** review [phase-10-0-prereg-review-2026-12-07.md](artifacts/phase-10-0-prereg-review-2026-12-07.md); amendment in `docs/PHASE_10_0_PREREGISTRATION.md`; `core/diffusion_sentiment.py`: fetch-time (sub-second) timestamps dropped by default (counts in `Events.dropped`, lenient count descriptive only), best kernel chosen on fit-set MSE, pre-event slope and pre/post ratio reported. 2 new tests; `tests/test_diffusion_sentiment.py` 27 passed; CI green before the merge of main. 2026-12-08: merged origin/main (agent team, PR #62) into the branch; conflicts were docs only (CLAUDE.md schedule text, this file).
**Problems / stuck:** sample size. Strict timestamp rule: 101 events / 19 holdout on 2026-12-06, far below the 200 bar, so slice 2 will be INSUFFICIENT DATA for some time.
**Next steps:** owner reviews/merges PR #61 (tier HIGH: changes a pre-registration). Then slice 2 (one real run) only after a recount shows >= 200 strict holdout events. Never lower the bar.
**Related open issues:** see BOARD.md.

## Previous — 2026-12-08 — Unified market data + live charts: Phase 0 proposal
**Current task:** owner asked to replace the laggy, not-live charts with one market data provider for stocks, crypto, FX, futures, options, with fallbacks, plus charting, scripts, backtesting, paper/live execution. Board T11.
**Finished:** audit + repo comparison + architecture in `docs/proposals/unified_market_data.md`. Docs only; nothing implemented.
**Key findings:** desktop lag = full Plotly HTML (plotly.js embedded) rewritten to a temp file and reloaded per update; live candles built from order-book mid, no volume; Dash moves only a dot every 1.5 s; only Binance crypto streams; four separate price paths disagree (chart, live tick, watchlist, paper marking).
**Proposal:** `core/market_data/` (provider protocol, fallback registry with circuit breaker, trade->bar aggregator, SQLite store, local WS hub) + one chart page with vendored lightweight-charts (Apache-2.0, attribution) used by both UIs; KLineChart backup; ccxt crypto fallbacks; Alpaca/Finnhub optional keys. GPL/AGPL repos (TradeX, OpenPineScript, PineTS) not bundled; LEAN/StockSharp reference only. degenview/wickline/tickview/opercharts not found as named.
**Problems / stuck:** waiting on owner OK; free live stock/futures data is limited (IEX/Finnhub/Yahoo delayed); cloud cannot reach Binance/Yahoo, so live checks need the Mac.
**Next steps:** S1 = `core/market_data` core + Binance/Yahoo providers + tests (MEDIUM). Then S2 hub + chart page.
**Related open issues:** PR #61 awaits owner review; board I7 (OpenBB), T5 (desktop chart freeze, likely same cause as A1).

## Previous — 2026-12-08 — Agent team live (PR #62 merged, scheduled tasks switched)
**Current task:** autonomous agent team. Design `docs/proposals/agent_team.md`, training guide `docs/proposals/training_your_agents.md`.
**Finished:** PR #62 merged 2026-12-08 by the owner: roles in `.claude/agents/` (team-lead, engineer, reviewer, quant-researcher, risk-officer, professor), `scripts/pr_risk.py` (+9 tests), file board `docs/team/BOARD.md` (+ DONE.md, LESSONS.md; Notion = read-only archive), `docs/lessons/CURRICULUM.md`, LOW-tier auto-merge rule in AGENTS.md/CLAUDE.md. **Deployed:** the old Notion-based cloud tasks were deleted and replaced (Berlin): lead brief 23:12, work session 23:28, reviewer pass 00:28 (may merge LOW PRs), lead debrief 01:22, Professor Sundays 23:41. All PR-only; live trading untouched.
**Problems / stuck:** first night of the new setup (2026-12-08) started without a lead brief (it had already run the old way at 23:12); the work session falls back to `ready` rows. Branch protection on main is still off (BOARD T10). Models were not changed (still default). `.github/agents/orchestrator.agent.md` and the old file specialists are now unused but not removed.
**Next steps:** watch the first 2-3 nights; owner closes the 15 obsolete Notion issues listed in BOARD.md; slice 3 = Mac snapshot job (runs when the laptop is awake); after ~2 weeks review the scorecard and the tiers.
**Related open issues:** PR #61 (Phase 10.0 review) awaits the owner; owner decisions on BOARD T5-T10.

## Previous — 2026-12-08 — Agent team ("company") design proposal
**Current task:** design an autonomous agent team (Team Lead, Engineer, Reviewer/QA, Quant Researcher, Risk Officer, Professor) and a guide for training it. Proposal only: `docs/proposals/agent_team.md`, `docs/proposals/training_your_agents.md`.
**Finished:** assessment of the current setup (owner is the only reviewer; file-area specialists with stale paths; orchestrator runbook still Mac/launch-date based and overridden by cloud task prompts; hand-copied `.claude/agents`; no feedback loop). Owner decision 2026-12-08: **low-risk auto-merge** (Reviewer may merge LOW-tier PRs after green CI; MEDIUM/HIGH stay with the owner). Implemented: docs only, PR open, not merged. Nothing is wired up yet.
**Also decided 2026-12-08:** six roles (Professor teaches a broad quant curriculum), token-thrifty schedule, board moved to `docs/team/BOARD.md` (open Notion tasks/issues migrated with links; Notion = read-only archive; 15 obsolete issues proposed for closing), Mac snapshot job may run when the laptop is awake.
**Slice 1 (same PR):** six role files in `.claude/agents/` (team-lead, engineer, reviewer, quant-researcher, risk-officer, professor), `scripts/pr_risk.py` + `tests/test_pr_risk.py` (9 passed), `docs/lessons/CURRICULUM.md`, AGENTS.md/CLAUDE.md auto-merge exception for LOW tier. Implemented and tested; not merged; scheduled tasks NOT yet switched (they still use the old runbook and Notion).
**Problems / stuck:** branch protection on main is not configured (BOARD T10), so auto-merge relies on the Reviewer checking CI itself. AGENTS.md still says no auto-merge; it changes in slice 1, not before.
**Next steps:** slice 2 = cloud-only orchestrator runbook; slice 3 = Reviewer/Professor scheduled tasks; slice 4 = Mac snapshot (if approved).
**Related open issues:** PR #61 (Phase 10.0 review) awaits owner review; plus the items in the 2026-12-07 block below.


## Latest: Phase 9.2 slice 1 harness (2026-11-16, PR #54 pending review)
Branch `research/phase-9-2-slice1-harness` from main 68bd60f. Adds `training_ground/experiments_9_2.py` (the frozen protocol
from docs/PHASE_9_2_PREREGISTRATION.md) and `tests/test_experiments_9_2.py` (26 tests, synthetic data only). 1758 passed, 1 skipped.
Not run on real data: no 9.2 number exists yet. Open items: confirm the family grouping (event_ticker prefix), and the F-bucket
exploratory output is null for now. Not merged, not deployed. Details: CONTINUATION_PLAN.md, 2026-11-16 entry.

## Older log — 2026-10-14

## Latest: design slice 2 — structure (2026-10-14, PR pending review, stacked on slice 1)
Branch `design/slice2-structure` (worktree `/private/tmp/algotrader-design-slice2`) is based on slice 1's branch, so merge PR #39
first. Adds shared design tokens (`core/design_tokens.py`), four workspaces in both apps, a watchlist with live quotes
(`core/watchlist.py`) and a read-only risk panel (`core/risk_view.py`). 1546 passed, 1 skipped. Journal tab and bracket
orders were deliberately not built (see evidence). Evidence and limits:
[design-slice2-structure-2026-10-14.md](artifacts/design-slice2-structure-2026-10-14.md). Not merged, not deployed.

## Previous: design slice 1 — safety and clarity (2026-10-13, PR #39 pending review)
Branch `design/slice1-safety-clarity` from main 47a9ded (worktree `/private/tmp/algotrader-design-slice1`). Both front
ends now show the account mode and a kill switch in the header, the age of the price on screen, a review step before
every manual order, and a Positions table with Close; shared logic in `core/trading_status.py`. Also fixes the desktop
broker selector not changing the order destination. 1530 passed, 1 skipped. Desktop checked offscreen only, so look at
the real window before merging. Evidence and limits:
[design-slice1-safety-clarity-2026-10-13.md](artifacts/design-slice1-safety-clarity-2026-10-13.md). Not merged, not deployed.

## Older log — 2026-10-14

## Latest: desktop backtest isolated from the paper account (2026-10-14, PR open)
Branch `claude/elastic-kalam-772fd4` from main `47a9ded`. `MainWindow.run_backtest()` no longer borrows and overwrites
the durable paper Simulator, and it no longer switches the Account panel to it. Reproduced first on a scratch
`PAPER_ACCOUNT_PATH`: in memory the positions and orders were wiped and the balance showed the backtest's Final Value; the
sqlite file kept its positions and orders. The backtest fee, though, was charged on the next paper order and persisted.
Regression test `tests/test_backtest_paper_isolation.py` (PyQt5 offscreen; skips in CI). Base suite 1505 passed,
1 skipped. Implemented and tested; not merged, not deployed. Evidence:
[desktop-backtest-paper-isolation-2026-10-14.md](artifacts/desktop-backtest-paper-isolation-2026-10-14.md).
Follow-ups (not done): reload fees in `SimulatedBroker._load_from_store_locked`; look at the intermittent
`test_two_processes_share_one_account` failure.

## Older log — 2026-10-07

## Latest: main 47a9ded after PRs #35-#37 (2026-10-06/07)
The owner merged #35 (post-merge validation of 79eaaa9 + news-quality fix slice 1 *proposal*), #36 (Kalshi `resolve`
stops after 3 consecutive connection failures) and #37 (read-only paper execution audit) on 2026-10-06 23:29. The
running checkout is on 47a9ded, so #36 is **deployed**. First live result 2026-10-07: the 17:09 resolve stopped early at
18:34:08 (61 skipped, rc=3); the 07:11 resolve did not trip (81 min, rc=3) because its failures were not consecutive
across sleep. Post-merge validation of 47a9ded (2026-10-07): base 1503 passed / 3.11 1505 passed (1 skipped each), main CI success.
Still open: the 07:05 Kalshi `collect` slot is lost when the Mac sleeps on battery (10-05/06/07, DNS at wake) and needs
the owner's overnight/sleep schedule decision; news-quality slice 1, the paper risk-baseline fix and the other two Day 98
candidate fixes are not implemented (owner decisions); Phase 9.2 HOLD (day 18 of ~28); Phase 9.4 not started.
Evidence: [kalshi-collector-outage-2026-10-02.md](artifacts/kalshi-collector-outage-2026-10-02.md),
[paper-execution-audit-2026-10-03.md](artifacts/paper-execution-audit-2026-10-03.md).

## Previous: main 79eaaa9 after PRs #31-#34 (2026-10-01)
The owner merged #31 (Phase 9.3 re-run, F FINDING), #33 (Kalshi `resolve` exits 3 on lookup errors), #34 (news quality
baseline, report only) and #32 (overnight-schedule proposal, docs only). Post-merge validation found no bugs:
[post-merge-validation-79eaaa9-2026-10-01.md](artifacts/post-merge-validation-79eaaa9-2026-10-01.md). The running checkout
is on 79eaaa9, so collectors use the rc=3 code from 2026-10-02 07:05. Still open: owner picks an overnight-schedule option;
news-quality fix slice is a proposal only ([news_quality_fix_slice.md](proposals/news_quality_fix_slice.md)); Phase 9.2
HOLD (~4 weeks of snapshots); Phase 9.4 (execution) not started.

## Previous: first 8-candidate research loop evaluation (2026-09-24)
Ran the research loop (`python -m core.research_loop run`) against a **scratch copy** of the canonical experiment log (SHA-256 verified unchanged). All 8 candidates remain on trial — 0 promoted, 0 retired. Trend overlay reduces drawdown in all four variants but produces no Sharpe edge, consistent with the Phases 6.7-6.9 pre-registration. EMA Crossover is closest to promotion (all non-CI tests pass; CI lower –0.93 under the 99.375% Bonferroni level). Evidence in [artifacts/research-loop-8cand-2026-09-24.md](artifacts/research-loop-8cand-2026-09-24.md) and its JSON sibling. Canonical promote/retire state untouched; applying decisions is an owner decision.

## Previous: optional AI research on Market Context
Branch `feat/ai-research-groq`, base `codex/news-event-timeline` (PR #21). Adds `core/ai_research.py`: an on-demand,
per-event Groq call (free tier, opt-in `GROQ_API_KEY`) that reasons only from the supplied headline/summary text
plus the existing `core/sentiment.py` label, returning `None` on any failure so the deterministic
`core/news_interpretation.py` reading is always shown regardless. Dash-only, button-triggered (not automatic).
See [feature evidence](artifacts/ai-research-2026-09-22.md). `GROQ_API_KEY` not yet in `.env` -- inert until the
owner adds one.

## Previous: chart-linked Market Context
Branch `codex/news-event-timeline`, base `215e62b`. Dash Market Context snapshots the loaded candles and fetches news on demand; core/news_interpretation.py supplies conditional explanations without model calls. Source/pipeline files intentionally untouched while provider PR16 is open. See [feature evidence](artifacts/news-context-2026-09-21.md) and Notion task https://app.notion.com/p/3e2d2ab050d98108bc0ddaa22221c02d . Implemented for review, not deployed. Full validation and PR links recorded on the task/PR.

Desktop, macro calendar and grounded model interpretation remain future slices; no predictive price curve or trading changes.

## Latest: orchestrator PR workflow
Owner requested removal of the overnight direct-main exception. Updated AGENTS.md, CLAUDE.md, the canonical orchestrator runbook, its Claude wrapper and both release-specialist definitions. Includes Claude PR #13 helper (7ab47ce), wired into the launcher/runbook, plus a regression fix preserving unpushed local commits when recreating worktrees. All implementation runs prepare task-branch PRs; no automatic merging. Pending review stays In progress. See [workflow evidence](artifacts/orchestrator-pr-workflow-2026-09-20.md) for validation and activation limits.

Notion: https://app.notion.com/p/3e0d2ab050d981218af5e78bd6a3fb90

## 2026-09-20 overnight: news failure classification (PR pending review)
Branch `orchestrator/day85-news-failure-visibility`: typed provider outcomes in `core/news_sources.py` / `core/news_health.py` / `core/news_pipeline.py`, smoke report treats `ok_empty` as healthy. Implemented and tested locally, not merged, not deployed. Evidence and limits: [news-failure-classification-2026-09-20.md](artifacts/news-failure-classification-2026-09-20.md).

## Previous delivery (historical evidence)

## Start here
Read [the owner-confirmed notebook](algotrader_notebook.html) and [remaining plan](CONTINUATION_PLAN.md). This slice starts at merged main `ad69e318cd7cdedbb3a06d63e900f054213564f4`, on `codex/news-health-handoff`, in `/private/tmp/algotrader-news-health`.

The current project is `/Users/jiayutee/Dev/Projects/Algorithmic_Trading_Complete_withGUI`; the desktop task originally pointed at an older backup. The running paper agent was not restarted or modified. Claude also had active worktrees: reconcile concurrent changes before merging.

## Delivered
`NewsPipeline.source_status()` and the existing health registry expose safe structured diagnostics. `scripts/smoke_news.py` probes actual configured sources, uses actual ticker/text routing, honors both Brave key aliases, and emits JSON. It does not score sentiment or open the news store. Credentials, article bodies, request URLs and raw exception text are excluded from the report.

[Evidence artifact](artifacts/news-source-smoke-2026-09-19.json): OpenBB delivered five raw items each for BTCUSDT and AAPL; other enabled sources returned empty/slow-empty/timed-out outcomes. This is degraded delivery, not a repaired news system. The artifact records the precommit base and dirty state at execution time.

[Notion task](https://app.notion.com/p/3e0d2ab050d981d5829def6cde9a4e9c).
GitHub: [PR #8](https://github.com/jiayutee/Algorithmic_Trading_Complete_withGUI/pull/8), implementation commit `603ac89`. Merged by Claude as `b3c8d51`; current main includes PRs #8–#11.

## Validation
- Focused: `python -m pytest tests/test_news_diagnostics.py tests/test_news_hardening.py tests/test_news_pipeline.py -q --tb=short` — 48 passed.
- Full: `python -m pytest --ignore=test_gui.py -q --tb=short` — 1,216 passed, 1 skipped, 14 warnings in 212.33 seconds.
- Live: `python scripts/smoke_news.py --symbols BTCUSDT AAPL --env-file /path/to/project/.env --output docs/artifacts/news-source-smoke-2026-09-19.json` — exit 0, both probes degraded, approximately 12 seconds total fetch time.
- Python: local Miniconda base 3.9. Full tests require OpenBB access to its user log directory; the sandbox-only attempt failed on that permission and was rerun with approval.

At original publication GitHub had not yet reported checks. Subsequent main CI passed after Claude merged PRs #8–#11. The counts above describe the original local run. Documentation copies were placed in the current project folder for discovery before merge; source code remains on the PR branch. If Git blocks checkout because those files are untracked, preserve or compare them against the PR before removing the duplicates.

## Next action
Follow item 1 in CONTINUATION_PLAN.md: typed provider failures and replayable fixtures. Do not infer provider causes from empty output. No paid feed was purchased, no news edge was proved, and no live trading was enabled. Historical plan items are not all completed.

## 2026-09-23 addendum — AI research activation smoke
Groq retired `llama-3.3-70b-versatile` (HTTP 404). Branch `orchestrator/day88-ai-research-smoke` changes the default to `openai/gpt-oss-120b` after one successful live verification call. The branch is unmerged. Evidence: [ai-research-smoke-2026-09-23.md](artifacts/ai-research-smoke-2026-09-23.md). Next: owner review. Optionally log Groq's error body on failure, and separate reports of past moves from forward reasoning in the prompt.

## 2026-11-17 addendum — Phase 10.0 pre-registration draft
Branch `orchestrator/phase10-0-prereg-20261117` (worktree `.claude/worktrees/orchestrator-phase10-0-prereg-20261117`) adds
`docs/PHASE_10_0_PREREGISTRATION.md` (DRAFT). Docs only, no code; it is not merged. Read-only news-store profiling counts only. Next: owner review, then slice 1 (synthetic harness).
Also checked the same night: the chart-freeze ticket's slice 1 (debug logging in `DataLoadWorker.run` and `_on_data_loaded`) is already on main, so no PR was opened for it.
The open step is still reproducing the freeze in the real app with DEBUG logging.

## 2026-11-22 addendum — Phase 10.0 pre-registration APPROVED
Owner approved `docs/PHASE_10_0_PREREGISTRATION.md` at the defaults (2026-09-01 start, 60/40 split, 48 h horizon, 6 h de-clustering, BTC raw / alts BTC-beta-adjusted). Draft merged earlier as PR #56; this slice records the approval only (docs, no code). Next: slice 1, the synthetic harness `core/diffusion_sentiment.py` with planted-signal tests; no real data until it is merged. Risk noted: 200 holdout events may not be reached with ~82 days of data, giving INSUFFICIENT DATA.

## 2026-11-22 addendum — Phase 10.0 slice 1 (synthetic harness), branch `research/phase-10-0-slice1-harness`
Implemented and tested (21 tests, synthetic data only): `core/diffusion_sentiment.py` (event construction, the four kernels, least-squares fit, day-block bootstrap, the pre-registered verdict) and `tests/test_diffusion_sentiment.py`. Operationalisations are recorded as a dated amendment in the pre-registration. Not merged until the PR is reviewed. No real data read; slice 2 (one real run) waits for the merge. The tau fit is weakly identified under random-walk noise (single-sample misses of ~30% are normal); the median over seeds is unbiased.

## 2026-11-23 addendum — PR #59 CI fix (timestamp resolution)
CI (Python 3.11, pandas 3.1.1) failed 2 diffusion tests while local runs (pandas 2.3.3) passed. Cause: `Events.day` divided `.asi8` by a nanosecond constant; pandas 3 stores these timestamps in microseconds, so every event landed on "day 0" and the day-block bootstrap collapsed to one block (zero-width intervals, so the placebo check failed). Fixed by computing whole UTC days via Timedelta division, which works at any resolution; regression test covers s/ms/us/ns. No pre-registered threshold or tolerance was changed. Reproduced locally by converting event times to microseconds (same error, same best_params as CI). Full suite passed locally (1795 passed, 1 skipped, Python 3.9 env); CI on the new head still to be confirmed.

## Older log — 2026-12-07

### Last task — 2026-12-07 — Phase 10.0 news diffusion (slice 1 merged); handoff file restructured
**Current task:** Phase 10.0, how news sentiment gets priced in over time (`docs/PHASE_10_0_PREREGISTRATION.md`, approved 2026-11-22). Slice 2 (ONE real-data run) is not started.
**Finished (merged to main):** #56 pre-registration draft; #58 owner approval recorded; #59 slice 1 synthetic harness `core/diffusion_sentiment.py` + tests (planted-signal recovery, noise false-positive rate, placebo, look-ahead check; also fixed a pandas 3 timestamp-resolution bug that broke the day-block bootstrap on CI); #57 Yahoo-search fallback so news carries dated headlines again. This PR: `CODEX_HANDOFF.md` renamed to `handoff.md` with this block.
**Problems / stuck:** (1) Sample size: read-only count of the news store (2026-12-06) gives 436 de-clustered events, 180 in the 40% holdout, below the pre-registered 200, so a run today ends INSUFFICIENT DATA. (2) Timestamp quality: 4,702 of 5,408 rows since 09-01 have microsecond-precision `datetime_utc`, the collector's fetch-time pattern; only 706 look like real publication times (strict view: 101 events, 19 in the holdout). `pub_time_is_fetch_time` is 0 on every row, so it does not catch this. The reaction model needs true publication time. (3) The decay parameter tau is weakly identified (single samples can miss by ~30%; the median over seeds is unbiased).
**Next steps:** (a) check whether #57 now yields whole-second source timestamps in new rows; (b) re-count in about two weeks (lenient count reaches 200 holdout events around 2026-12-20 at ~4.6 events/day); (c) if only whole-second rows count, write that rule as a dated amendment BEFORE the run, never after seeing numbers; (d) then slice 2 once, then slice 3 (teaching doc and plot). Never lower the 200 bar.
**Related open issues:** shadow ledger (`python -m core.portfolio_shadow update`) started 2026-11-15, daily launchd job NOT installed, no conclusion before 180 forward days; paper runner last restarted 2026-10-14, so it does not run newer main; desktop "Older" button unverified on a real display; GitHub branch protection not configured; Kalshi collector exit code 3 after sleep; Kalshi 9.2 and Phase 4.3 hold decisions are the owner's; Hawkes lesson continues in the notebook (artifact v16): numerical fitting and the Kalshi timing link are next.

## Older log — 2026-12-08

### Last task — 2026-12-08 — Agent team ("company") design proposal
**Current task:** design an autonomous agent team (Team Lead, Engineer, Reviewer/QA, Quant Researcher, Risk Officer, Professor) and a guide for training it. Proposal only: `docs/proposals/agent_team.md`, `docs/proposals/training_your_agents.md`.
**Finished:** assessment of the current setup (owner is the only reviewer; file-area specialists with stale paths; orchestrator runbook still Mac/launch-date based and overridden by cloud task prompts; hand-copied `.claude/agents`; no feedback loop). Owner decision 2026-12-08: **low-risk auto-merge** (Reviewer may merge LOW-tier PRs after green CI; MEDIUM/HIGH stay with the owner). Implemented: docs only, PR open, not merged. Nothing is wired up yet.
**Also decided 2026-12-08:** six roles (Professor teaches a broad quant curriculum), token-thrifty schedule, board moved to `docs/team/BOARD.md` (open Notion tasks/issues migrated with links; Notion = read-only archive; 15 obsolete issues proposed for closing), Mac snapshot job may run when the laptop is awake.
**Slice 1 (same PR):** six role files in `.claude/agents/` (team-lead, engineer, reviewer, quant-researcher, risk-officer, professor), `scripts/pr_risk.py` + `tests/test_pr_risk.py` (9 passed), `docs/lessons/CURRICULUM.md`, AGENTS.md/CLAUDE.md auto-merge exception for LOW tier. Implemented and tested; not merged; scheduled tasks NOT yet switched (they still use the old runbook and Notion).
**Problems / stuck:** branch protection on main is not configured (BOARD T10), so auto-merge relies on the Reviewer checking CI itself. AGENTS.md still says no auto-merge; it changes in slice 1, not before.
**Next steps:** slice 2 = cloud-only orchestrator runbook; slice 3 = Reviewer/Professor scheduled tasks; slice 4 = Mac snapshot (if approved).
**Related open issues:** PR #61 (Phase 10.0 review) awaits owner review; plus the items in the 2026-12-07 block below.
