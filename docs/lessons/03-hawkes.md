# Lesson 3: Hawkes processes (review sheet)

Status: **In progress**. Live tutoring happens in the owner's chat thread; this sheet is the record of the steps
covered so far plus a preview of the next one. It is not a new lesson.
Project link: Phase 10.2 (BOARD T3), notebook section 10.2. No Hawkes code exists in the repo yet.

## Why it matters for AlgoTrader
News, trades and Kalshi price moves arrive in clusters: one headline triggers follow-ups, one big trade triggers more.
A plain Poisson model (constant rate) says "the next event is equally likely any time". A Hawkes model says "an event
just happened, so more are likely soon, and that excitement fades". Phase 10.2 asks whether that clustering is real
and strong enough to matter for timing (e.g. how long a news burst keeps moving a Kalshi price).

## Covered so far

### 1. Intensity λ(t) with μ, α, β ✓
λ(t) = μ + Σ over past events tᵢ of α·e^(−β(t − tᵢ))
- μ = background rate (events that come "from outside").
- α = jump in rate right after each event.
- β = how fast that jump fades (half-life = ln2/β).
Example: μ = 0.15/h, α = 1, β = 2/h, events at 0 and 0.5 h. At t = 0.5 h: λ = 0.15 + 1·e^(−1) = 0.52/h.

### 2. Branching ratio n = α/β and family size ✓
n = expected number of *direct* follow-ups each event triggers. Each follow-up triggers n more, and so on.
Total family per outside event = 1 + n + n² + … = 1/(1 − n). Needs n < 1, or the process explodes.
Example: n = 0.5 → each outside event brings 2 events in total.

### 3. Long-run rate μ/(1 − n) ✓
Average rate = outside rate × family size. Example: μ = 2/day, n = 0.5 → 2 × 2 = **4 events/day**.

### 4. Log-likelihood ✓
log L = Σ log λ(tᵢ) − ∫₀ᵀ λ(t) dt
- First term = **reward**: high rate exactly where events happened.
- Second term = **penalty**: total events the model expected over the window (stops it just saying "rate = ∞").
Worked example: events at 0, 0.5, 0.8 h, window T = 10 h.
- Poisson μ = 0.3: 3·log 0.3 − 0.3·10 = **−6.61**
- Hawkes μ = 0.15, α = 1, β = 2: λ at events = 0.15, 0.52, 0.90 → reward −2.66; penalty 1.5 + 0.5·3 = 3.0 → **−5.66**
The Hawkes model wins (less negative) because these three events are bunched together.

### 5. Numerical fitting ✓
No closed form, so a computer searches: start from a guess, nudge μ, α, β uphill on log L, keep α/β < 1.
- Run from several starting points (multi-start); local hills exist.
- The recursion R(i) = e^(−β(tᵢ − tᵢ₋₁))·(1 + R(i−1)) makes each step fast (no double loop).
- Standard errors come from the curvature of log L at the top: sharp peak = precise, flat peak = vague.
- If 9 of 10 fits say n ≈ 0.55 and one says n ≈ 0.95 with a slightly higher score, suspect a boundary artefact
  (n hugging 1 fakes clustering out of a slow trend). Check the score gap, and fit each half of the data separately.

### 6. Kalshi timing link ✓
- n = share of moves that are direct follow-ups; 1/(1 − n) = burst size.
- 1/β = typical wait for a follow-up.
- Follow-ups still expected s hours after an event, if none has come yet: n·e^(−βs).

## Next step (preview): reading n from a real fit
A fit prints numbers like `n = 0.55 ± 0.08`. Three questions turn that into a decision:
1. **Is it clearly above 0?** 0.55 ± 2×0.08 → roughly 0.39 to 0.71. Zero is far outside, so clustering looks real.
2. **Is it suspiciously near 1?** n ≈ 0.95+ usually means the model is soaking up a trend or a rate change
   (e.g. more news on weekdays), not true contagion. Fix the background first (e.g. let μ vary by hour/weekday).
3. **Does it beat Poisson after paying for its extra parameters?** AIC = 2k − 2·log L (lower is better; k = parameters).
   From the worked example above: Poisson (k = 1) AIC = 2 + 13.22 = **15.22**; Hawkes (k = 3) AIC = 6 + 11.32 = **17.32**.
   Poisson wins: with only 3 events, the better score does not pay for two extra parameters.
   Lesson: a Hawkes fit on a handful of events proves nothing. Phase 10.2 needs hundreds of events per series.

### Preview, part 2 (added 2026-12-20): when does Hawkes win?
Rule of thumb from AIC: each extra parameter costs 1 point of log L. Hawkes has 2 more than Poisson (α, β),
so it must improve log L by **more than 2** to win. Above it improved by −5.66 − (−6.61) = 0.95: not enough.
Now repeat the same 3-event bunch **10 times**, 10 h apart (30 events, window 100 h). By 10 h later the
excitement has faded (e^(−20) ≈ 0), so each bunch scores almost exactly like the first one:
- Poisson μ = 0.3 (still the best flat rate, 30/100): log L ≈ 10 × (−6.61) = **−66.1**, AIC = 2 + 132.2 = **134.2**
- Hawkes (same μ, α, β): log L ≈ 10 × (−5.66) = **−56.6**, AIC = 6 + 113.2 = **119.2**
Hawkes now wins by 15 AIC points. Same pattern, more evidence: the gain grows with the data, the 4-point
parameter cost does not. That is why Phase 10.2 needs hundreds of events before reading n.

## Question log (all lessons so far, oldest first)
Live notes with the same content: [Hawkes process lesson notes](https://claude.ai/artifact/Xw2zfR7EVXkjinwN8B41Um) (Claude Doc, updated each step).

| # | When | Question | Answer |
|---|---|---|---|
| Q1 | Nov (notebook) | Does a large β cool a burst fast or slow? | Fast: 1/β is the fading time (β = 4/h → ~15 min). |
| Q2 | Nov (notebook) | Why are α and β separate? | α = jump size, β = how long it lasts. n = 0.5 can be α = 2, β = 4 (15 min) or α = 0.25, β = 0.5 (2 h). |
| Q3 | Nov (notebook) | Poisson vs Hawkes in plain words? | Poisson: steady, independent. Hawkes: each event raises the chance of more, so events bunch. |
| Q4 | 7 Dec | μ = 2/day, n = 0.5: events in 10 days? | Owner answered 12 (added the cluster once). Correct: 20 outside events × 2 = **40**. |
| Q5 | 7 Dec (owner) | What is mean lambda / μ/(1 − n)? | Long-run average rate = outside rate × cluster size 1/(1 − n): 2 × 2 = 4/day. |
| Q6 | 7 Dec | Events evenly spaced at 1, 5, 9 h: which model wins? | Poisson: no bunching, so α → 0. |
| Q7 | 7 Dec | 10 fits: nine n ≈ 0.55, one n ≈ 0.95 scoring higher? | Suspect 0.95 (boundary artefact); check score gap, fit each half. |
| Q8 | 21 Dec (owner) | Why is generation i of follow-ups nⁱ? | Every event, follow-ups included, adds the same boost, so each triggers n children: 100 → 50 → 25 (n = 0.5); total 100/(1 − n) = 200. |
| Q9 | 21 Dec (owner) | How do you derive μ/(1 − n) from total follow-ups? | Window T: μT outside events × cluster 1/(1 − n) = μT/(1 − n); ÷ T → μ/(1 − n). Shortcut: rate = μ + n·rate. |
| Q10 | 21 Dec (owner) | Where does the log-likelihood formula come from? | Tiny slices dt: event slice ≈ λ·dt, empty slice ≈ e^(−λ·dt). Multiply all, take log: Σ log λ(tᵢ) − ∫λ dt (+ N·log dt, same for every model, dropped). |
| Q11 | 21 Dec (owner) | What is the formula for Poisson? | Flat rate λ = μ (Hawkes with α = 0). Expected events μT; log L = N·log μ − μT (3·log 0.3 − 3 = −6.61); best μ = N/T. P(k in T) = (μT)^k e^(−μT)/k!. |
| Q12 | 21 Dec (owner) | Fitting sounds like ML training? | Yes: ML minimises a loss that is usually minus a log-likelihood; here we maximise log L. Differences: 3 interpretable parameters, little overfitting, standard errors. |
| Q13 | 21 Dec (owner) | How does the fast-scoring recursion work? | R = leftover boost of all earlier events (units of α). Next event: old R fades and the previous event adds 1, both over the same gap: R(tᵢ) = e^(−β·gap)(R(tᵢ₋₁) + 1). β = 1, events 0, 0.5, 0.8 → R(0.8) = 1.19 = e^(−0.8) + e^(−0.3). |
| Q14 | 21 Dec (owner) | Is the Kalshi-section β the Hawkes β? | Yes, the fitted fading speed. Not the finance beta (co-movement with BTC, Phase 10.0). |
| Q15 | 21 Dec (owner) | SE formula: σ/√N? | σ/√N is for an average. For a fitted parameter: SE = 1/√(−d²log L/dθ²) at the top. Poisson: SE(μ) = √N/T = μ/√N (N = 3, T = 10 → 0.17). Several parameters: invert the Hessian; SE(n) follows from α, β. |
| Q16 | 21 Dec | n = 0.30 ± 0.20: clustering clearly real? | Owner answered correctly 22 Dec: no, −0.10 to 0.70 includes 0. |

Q17-Q20 are the numbered check questions in the live notes doc; the table continues with the owner's next questions.

| # | When | Question | Answer |
|---|---|---|---|
| Q21 | 22 Dec (owner) | What does "is the clustering real?" mean? | Luck bunches events too (Poisson 1/h: ~8% of hours get 3+). Real = more bunching than luck; n ± 2·SE reaching 0 means luck could explain it. |
| Q22 | 22 Dec (owner) | Why does 0 in the range make clustering "not real"? | It makes it *not proven*, not false: n = 0 (Poisson) fits about as well. 4× the events halves the SE (0.30 ± 0.20 → 0.10 to 0.50 excludes 0). |

Owner answers 2026-12-22, all correct: check questions 1 (n = 0.3, 1.43/h), 3 (0.074) and the n = 0.30 ± 0.20 question (not clearly real).

## Taught since the log (live, 2026-12-22 and 12-27)
- Reading n: n ± 2·SE, does it include 0? ✓
- AIC = 2k − 2·log L; Hawkes needs > 2 points of log L gain ✓ (check question 5 answer given 12-27: Poisson, 242 vs 243)
- n near 1 is suspect: a time-varying background (weekday/weekend, trend) fakes clustering; refit with μ varying ✓ (check question 4 pending)
- Next: goodness of fit (does the fitted model match the data?)

## Common mistake
Reading a high n as "news moves prices a lot". n is about **timing** (events cause more events), not about the
**size** of price moves. A process can cluster strongly (n = 0.8) while each move is tiny. Size is Kyle's lambda
territory (Lesson 2); timing is Hawkes.

## Check questions
1. μ = 1/h, α = 0.6, β = 2/h. What are n and the long-run rate?
2. Events evenly spaced at 1, 5 and 9 h (window 10 h). Which model wins on log-likelihood, Poisson or Hawkes, and why?
3. (Answered correctly 2026-12-22) n = 0.55, β = 2/h. One hour after a headline and no follow-up yet: how many
   follow-ups are still expected?
4. (Preview) A fit on 400 news events gives n = 0.97 ± 0.02. What do you check before believing it?
5. (Preview) Poisson log L = −120.0, Hawkes log L = −118.5. Which wins on AIC?

---

### Answers
1. n = 0.6/2 = 0.3; long-run rate = 1/(1 − 0.3) ≈ **1.43 events/h**.
2. **Poisson** (or Hawkes with α → 0, which is the same thing). Evenly spaced events show no bunching, so the excitement
   term adds penalty without placing high rate where events actually are.
3. 0.55·e^(−2·1) = 0.55 × 0.135 ≈ **0.07**. The burst is almost certainly over.
4. That n is close to 1: test whether a time-varying background (hour of day, weekday, a trend) explains it, compare
   fits on each half of the data, and compare AIC against that richer-background model, not only against flat Poisson.
5. **Poisson.** Hawkes gains 1.5 in log L, less than the 2 it needs: AIC Poisson = 2 + 240 = 242, Hawkes = 6 + 237 = 243.
