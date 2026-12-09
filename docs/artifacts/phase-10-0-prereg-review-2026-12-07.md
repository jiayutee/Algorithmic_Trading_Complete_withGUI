# Review of the Phase 10.0 pre-registration (PR #56) — 2026-12-07

PR #56 merged on 2026-11-22 and the owner approved the protocol the same day, so this is a post-merge review.
It reviews `docs/PHASE_10_0_PREREGISTRATION.md` and the slice-1 code that implements it (`core/diffusion_sentiment.py`, PR #59).
No real data was read and no number was computed. Slice 2 (the one real-data run) has not happened, so every fix below can
still go in as a dated amendment BEFORE the run, which the protocol allows.

## Verdict
The design is sound: time split, holdout-only verdict, day-block bootstrap, de-clustering, past-only beta and a placebo
window are the right ingredients, and the "not a trading signal" framing is correct. Two issues should be fixed before
slice 2 runs (1 and 2). The rest are smaller and can be recorded as known limits.

## Must fix before the real-data run
1. **Event times are mostly fetch times, not publication times.** Rule 1 only drops timestamps at exactly midnight.
   The handoff count (2026-12-06) shows 4,702 of 5,408 rows since 09-01 have microsecond `datetime_utc`, the
   collector's fetch-time pattern, and `pub_time_is_fetch_time` is 0 on every row so it does not flag them.
   A fetch-time stamp is LATE by up to a day, so t0 lands after the real reaction: the true drift is counted in
   the pre-event window (criterion (c) fails for the wrong reason) and the fitted kernel looks "Instant" or Null.
   The 1 h resolution claim in "Known weaknesses" does not hold for those rows.
   Suggested amendment: keep only rows whose timestamp has whole-second precision from the source (or an explicit
   source publication field), report the lenient count alongside, and record that rule before looking at returns.
   Cost: the strict view had 101 events / 19 holdout on 2026-12-06, so the 200 bar will take months. That is the
   honest outcome; do not lower the bar.
2. **The best kernel is chosen on the holdout.** `diffusion_verdict` picks `best = min(non-null kernels, key=holdout MSE)`
   and then tests (b) on that same holdout. Picking the best of three on the data used to test it biases (b) towards
   passing. The text says parameters come from the fit set but is silent on which kernel; choose it on fit-set MSE
   (one-line change) and state it in the amendment.

## Should note or tighten
3. **The placebo passes by default when the sample is small.** (c) passes if the 95% interval of the pre-event slope
   includes 0. With ~200 noisy events that interval is wide, so "no evidence of a pre-move" is easy to get even when a
   pre-move exists. Report the pre-event slope as a fraction of the post-event beta next to the verdict, and consider
   an equivalence-style rule (e.g. upper bound of |pre-slope| below half of |beta|). The text also says "drift in the
   sentiment direction" (one-sided) while the code checks two-sided; pick one.
4. **Long horizons dominate the fit.** Least squares over h = 1..48 pools CARs whose variance grows with h, so the fit
   is driven by the last hours and the early shape (where Instant vs Exponential vs Bass differ) carries little weight.
   This explains the weak tau identification seen in slice 1. Weighting each horizon by 1/h, or reporting tau as
   descriptive only (which the protocol already does), is enough.
5. **Main text vs amendment.** The text says "least squares on CAR(h) / s_i"; the amendment fits CAR(h) on beta*s*K(h).
   The amendment is the safe one (dividing by small s blows up). Strike the old phrase in the next amendment.
6. **Labeller scales.** s = positive - negative mixes deepseek and rule-based scores. The deepseek-only holdout is
   already planned; also report how many holdout events are rule-based so a mismatch is visible.
7. **Cross-ticker overlap.** A BTC headline and several alt headlines in the same hour are not independent. The day-block
   bootstrap covers this; no change needed, just worth a line in the limits.

## Recommendation
Write one dated amendment covering 1, 2 and 3 (and the wording fix 5) before slice 2, plus the matching small code change
for 2 with a test. Keep the 200-event bar. Expect INSUFFICIENT DATA for a while under the strict timestamp rule.
