# Kyle's lambda, explained with our own numbers

A learning sheet for Phase 10.1. Every real number comes from the single run of 2026-12-21
([results](PHASE_10_1_RESULTS.md), [plan written before the run](PHASE_10_1_PREREGISTRATION.md)). Examples with made-up numbers say **toy**.

**In one sentence:** lambda says how far the price moves when buyers outnumber sellers by a given amount, and in our 8 coins that move was,
on average, still there a day later.

## 1. The three characters
Kyle's 1985 story has three people trading one asset:

| Character | What they do |
|---|---|
| **Informed trader** | Knows something about the true value. Buys if the price is too low, but in modest size, to avoid giving it away. |
| **Noise traders** | Trade for reasons unrelated to value (need cash, rebalancing, boredom). They are the informed trader's camouflage. |
| **Market maker** | Sees only the **total** order flow, not who sent it. Sets the price. |

The market maker's problem: "Net buying came in. Is it someone who knows, or just noise?" They cannot tell, so they compromise and move the
price a little for each unit of net buying. That "little" is lambda:

    price move = lambda x net buying

In Kyle's model lambda = (uncertainty about the value) / (2 x size of the noise). More secrets raise it. More noise lowers it, because any
single order says less.

**Toy:** the value is typically $2 away from today's price, and noise is typically 1,000 units. Then lambda = 2 / (2 x 1,000) = **$0.001 per
unit**. If the informed trader knows the asset is worth $2 more, the model says they buy 1,000 units. That moves the price by $1: half of what they
know leaks into the price in one round.

## 2. How we measured it
We cannot see who is informed. We can see who was in a hurry: a **taker** crosses the spread to trade at once. For each coin and hour:

- **Net buying** = dollars bought by takers minus dollars sold by takers, as a percentage of that coin's normal hourly turnover
  (its average over the previous 30 days).
- **Return** = how far the price moved in that hour, in basis points (1 bp = 0.01%).

Lambda is the slope of the line through those points.

**Real number, BTC:** a normal hour turned over about $54M, so 1% is $540,000 of net buying. BTC's lambda was 0.97, so such an hour went with a
rise of 0.97 bp: about **$0.97 on a $10,000 holding**. For the 8 coins together it was **1.04 bp per 1%** (95% interval 0.97 to 1.13).

## 3. Does the move stay?
That buying and rising go together is no surprise. The informative question is what happens next:

- **It stays**: what you would expect if the buyers knew something.
- **It fades**: the buyers were only in a hurry. The price was pushed up for a moment and slid back.

So we measured the move twice, over the same hour and over that hour plus the next 24, and divided:

    pi = (move after 24 hours) / (move in the same hour) = 1.109 / 1.042 = 1.06

pi = 1 means all of it stayed and pi = 0 means all of it faded. The rule was fixed before the run: "mostly permanent" only if the **whole**
95% interval is above 0.5. It was 0.88 to 1.23, so the verdict is **MOSTLY PERMANENT**.

## 4. The bounce: a small trap
**Toy:** sellers get $100.00 and buyers pay $100.02. Nothing changes in value, but a sell followed by a buy makes the last price jump by 2 cents.
That is a toll for trading, not information. The regression has a separate term, theta, for a switch from net selling to net buying (or back).

**Real numbers:** leaving theta out raises lambda from 1.04 to 1.13, about 9%. Without the correction, some of the toll would be counted as
information. Theta was 4.8 bp, so an hour that switches from net selling to net buying gets 2 x 4.8 = 9.6 bp from this term. That looks far too
large to be only the bid-ask spread of a coin like BTC, so theta probably also picks up other effects of the switch. We did not study which.

In the 24-hour regression the same term backfires: it takes credit for the slide-back we want to measure. On synthetic data with a planted pi
of 0.5 it read 0.25, so it was removed there **before** the real run (amendment A1).

## 5. Shrinkage: how much to trust one coin
A coin's own estimate is partly luck. Shrinkage pulls it towards the group average, and more so the noisier it is:

    trust = (real spread between coins) / (real spread between coins + this coin's own noise)     (both as variances)
    final = trust x own estimate + (1 - trust) x group average

| Coin | Own estimate | Trust | Final |
|---|---|---|---|
| ADA | 2.214 | 0.996 | 2.208 |
| ETH | 1.180 | 0.998 | 1.180 |
| LINK | 1.166 | 0.998 | 1.166 |
| XRP | 0.982 | 0.996 | 0.982 |
| BTC | 0.970 | 0.998 | 0.970 |
| LTC | 0.795 | 0.998 | 0.795 |
| BNB | 0.794 | 0.998 | 0.795 |
| TRX | 0.241 | 0.999 | 0.241 |

Almost nothing moved. With 6,984 hours per coin there is little luck left to correct (the noise is probably somewhat understated, see the results page).

**When it would matter (toy, BTC's real noise scaled up):** with only 24 hours of data the noise would be about 17 times larger. Trust falls to
about 0.59, and BTC's 0.970 is pulled to about 1.00, on its way to the group's 1.04. Little data: lean on the group. Lots of data: let the coin speak.

## 6. What this does not tell us
- **Not that takers are informed.** If hourly returns are close to unpredictable, *anything* that moves with the price in an hour shows a pi near 1.
  That includes people who only buy because the price is already rising. We ruled out "it mostly fades". We did not prove "they knew".
- **Not a way to make money.** You know an hour's net buying only when the hour is over, and the move has happened by then. The next hour's
  slope was 0.02 bp per 1%, about 2% of the same-hour one, before any costs.
- **Not a constant.** Lambda was 1.94 in the earlier period (December 2024 to February 2026) and 1.04 in the later one. We did not study why.
- One exchange, two years, hourly bars.

## 7. Check yourself
1. **Toy:** a coin's lambda is 2 bp per 1%, and net buying was 3% of a normal hour. What move goes with it?
2. **Toy:** the same-hour move is 10 bp and the move after 24 hours is 4 bp. What is pi? If its interval is 0.2 to 0.6, what is the verdict?
3. Noise traders double and nothing else changes. What happens to lambda in Kyle's model, and why?
4. Why does pi = 1.06 not prove that buyers knew something?

<details><summary>Answers</summary>

1. 2 x 3 = 6 bp, or 0.06%.
2. pi = 4 / 10 = 0.4. The interval includes 0.5, so the verdict is UNDETERMINED, even though 0.4 is below 0.5.
3. It halves. Each order is more likely to be noise, so the market maker moves the price less.
4. Price-chasing buyers would give the same picture: when returns are hard to predict, a move that has happened tends to stay, whoever caused it.

</details>

**Where the code is:** `core/kyle_lambda.py` (method), `training_ground/experiments_10_1.py` (the one run; it refuses to run twice),
`training_ground/results/phase_10_1_kyle_lambda.json` (all numbers).
