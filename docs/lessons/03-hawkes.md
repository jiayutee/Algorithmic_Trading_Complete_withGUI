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

### 6. Kalshi timing link ✓ (one check question still open)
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

## Common mistake
Reading a high n as "news moves prices a lot". n is about **timing** (events cause more events), not about the
**size** of price moves. A process can cluster strongly (n = 0.8) while each move is tiny. Size is Kyle's lambda
territory (Lesson 2); timing is Hawkes.

## Check questions
1. μ = 1/h, α = 0.6, β = 2/h. What are n and the long-run rate?
2. Events evenly spaced at 1, 5 and 9 h (window 10 h). Which model wins on log-likelihood, Poisson or Hawkes, and why?
3. (Open from the live session) n = 0.55, β = 2/h. One hour after a headline and no follow-up yet: how many
   follow-ups are still expected?
4. (Preview) A fit on 400 news events gives n = 0.97 ± 0.02. What do you check before believing it?

---

### Answers
1. n = 0.6/2 = 0.3; long-run rate = 1/(1 − 0.3) ≈ **1.43 events/h**.
2. **Poisson** (or Hawkes with α → 0, which is the same thing). Evenly spaced events show no bunching, so the excitement
   term adds penalty without placing high rate where events actually are.
3. 0.55·e^(−2·1) = 0.55 × 0.135 ≈ **0.07**. The burst is almost certainly over.
4. That n is close to 1: test whether a time-varying background (hour of day, weekday, a trend) explains it, compare
   fits on each half of the data, and compare AIC against that richer-background model, not only against flat Poisson.
