## Part 5: how accurate is it, and when will competitors discount?

This stage adds two analyses:

1. **The accuracy test** (`backend/pricelab/models/accuracy/`): hide the last weeks of data,
   fit three forecasters on the rest, and score them on what really happened.
2. **The reverse model** (`backend/pricelab/models/reverse/`): explain what drives competitors'
   discounts, and forecast the probability that competitor *k* discounts category *c* in each
   of the next weeks.

Both are about *honesty*. The accuracy test checks that the forecasts, and their stated
uncertainty, hold up on data the model never saw. The reverse model checks its own probability
forecasts on past weeks before it is allowed to forecast the future.

---

### Part 1: the accuracy test (backtest)

#### The idea: test on levels the bot never trained on

If you train a game AI on level 1 and then measure how well it plays level 1, the score says
nothing about level 2. Forecasting is the same: a model scored on the data it was fitted on
looks better than it is. So we **hold out** the last *H* weeks (8 by default), fit every model
on the data before them, forecast those weeks, and compare with the real sales.

#### Time-series cross-validation, and why not split at random

In ordinary machine learning you often shuffle the rows and hold out a random 20%. With time
series that is a bug: a model trained on Tuesday and Thursday "predicts" Wednesday by
interpolating, using the future to forecast the past. This is called **leakage** (look-ahead):
information that would not have been available at forecast time leaks into the forecast. It
makes every model look better than it is, and the fancier the model, the more it can exploit
it.

So the split is by **time**. With the last date *T* and test length *H* weeks:

```
fold r = 0..R-1:  test  = the r-th of the last R blocks of 7H days
                  train = everything before that block      (an "expanding window")

R = 3:   [========== train ==========][ test 1 ]
         [=============== train ===============][ test 2 ]
         [==================== train ====================][ test 3 ]
```

With `rolling_origins = 1` this is the simple "train up to the last 8 weeks, test on them". With
several origins every model is refitted before each block, and the errors of all blocks are
pooled. That averages out the luck of one particular window (one that happens to contain Black
Friday, say). In the code, `splits.make_folds` builds the folds and
`splits.truncate_dataset` cuts the dataset at the end of training. A test checks that the GLM's
fitting function never receives a row from its test window.

#### The three contestants

1. **Seasonal naive** (the baseline every forecaster must beat): "sales will be what they were
   on the same weekday a season ago". For a forecast made at the end of training *T*, for day
   *T + h*, with season length *m*:

   ```
   ŷ(T + h) = y(T + h − m·(k + 1)),   k = ⌊(h − 1)/m⌋
   ```

   With at least a year of history, *m* = 364 days (52 weeks, so the weekday matches): last
   year's same weekday, which also carries last year's holidays. With less, *m* = 7, and the
   formula repeats the **last training week**. It must not use "last week" once last week is
   inside the test window, because those sales were not known when the forecast was made. A test
   overwrites all test-period sales with 9999 and checks that the baseline does not change.
2. **The GLM** (the forward model M2 or M1, fitted on the training cut by the same code as the
   Drivers page). It predicts expected demand μ for each test row.
3. **LightGBM**, gradient-boosted decision trees, on the same inputs plus the product id as a
   categorical feature. Its event columns hold the GLM's *event exposure*: 1 on the event days
   and a linear ramp in the week before the big retail events (`features.calendar`). With plain
   0/1 event flags the trees could not see the week before Black Friday coming, while the GLM
   could: an unfair race. (Found when the integration test showed LightGBM under-forecasting
   the Black Friday build-up week by 24%; with the ramp it is 18%, and its WAPE improved a
   little.)

**This is a conditional forecast.** Both models are given the *actual* test-period prices,
competitor prices, stock and holidays. Those are known only after the fact, so the test
measures "how well does the model predict sales *given* the prices we set?". That is exactly the
question a pricing model must answer ("if I set this price, what happens?"), but it is not
the same as forecasting next month blind, which would also require forecasting competitor
prices. The app says so in its notes.

#### Demand vs. sales: the stockout trap

The truth we can score against is **units sold**, but a shop that runs out of stock sells less
than the demand: `sales = min(demand, stock)`. A demand model compared directly with sales would
look biased upwards on every sold-out day. There are two ways out:

- **Drop the stockout days.** It is tempting, but wrong: a day sells out *because* demand was
  high. Dropping those days selects on the outcome and keeps mostly the low-demand days, so every
  model's error looks smaller than it is, on exactly the days that matter most.
- **Forecast expected sales.** Where stock *S* is known, forecast `E[min(D, S)]`. This is what
  the backtest does.

For a negative-binomial demand there is a neat closed form. With *m* = ⌊S⌋:

```
min(D, S) = D if D ≤ m, otherwise S
E[min(D, S)] = E[D·1{D ≤ m}] + S·P(D > m)
```

The first term is a "partial mean". For the negative binomial with size θ and success
probability p = θ/(θ + μ), there is an identity: `k·P_θ(D = k) = μ·P_{θ+1}(D = k − 1)`
(the same p, size one higher). Summing over k ≤ m gives

```
E[min(D, S)] = μ·F_{NB(θ+1, p)}(m − 1) + S·(1 − F_{NB(θ, p)}(m))
```

So two CDF calls give the answer, with no sum over thousands of possible demand values. The
tests compare it with a brute-force sum (to 1e-9) and with 400,000 simulated days.

LightGBM is trained on sales directly, with own stock as one of its features, and its forecast
is capped at the stock. The seasonal naive is capped at the stock too, so every model gets the
same information.

#### The error metrics

For actual sales y_i and forecasts ŷ_i over the n test product-days:

| Metric | Formula | Reads as |
|---|---|---|
| WAPE | Σ\|y − ŷ\| / Σ y | total absolute error as a share of total sales |
| MAE | Σ\|y − ŷ\| / n | average miss, in units |
| RMSE | √(Σ(y − ŷ)² / n) | like MAE, but big misses count more |
| bias | Σ(ŷ − y) / Σ y | positive = over-forecasting, as a share of sales |

A worked example: actual [0, 2, 4, 6], forecast [1, 2, 3, 9]. The errors are [1, 0, −1, 3], so
WAPE = 5/12 = 41.7%, MAE = 1.25, RMSE = √(11/4) = 1.66, and bias = 3/12 = +25%.

**Why WAPE and not the usual percentage error (MAPE)?** MAPE divides each error by that day's
sales, and many product-days sell zero, so it divides by zero. WAPE divides once, by total
sales, so it is always defined and weights each product by its volume.

#### Prediction intervals and coverage

A forecast of "5 units" is incomplete without "and probably between 2 and 9". An 80%
**prediction interval** should contain the actual value 80% of the time. **Coverage** is the
share of actuals that really fell inside. If a model's 95% intervals contain only 85% of the
outcomes, it is over-confident: it claims more certainty than it has. That is the same check as
verifying that a slot's advertised RTP matches millions of simulated spins.

**The discreteness problem.** Sales are whole numbers. For a slow seller, P(Y ≤ 1) might be
0.74 and P(Y ≤ 2) 0.91. No interval with whole-number edges holds exactly 80%: it holds either
74% or 91%. Counting naively, a perfectly correct model would show 88% coverage for its "80%"
intervals, and you could not tell a good model from a bad one.

The fix is to let the edge values count *partly*. Think of the predictive CDF F as cutting the
interval [0, 1] into slices, one per possible outcome. The outcome y owns the slice
[F(y − 1), F(y)]. The central 80% interval owns [0.1, 0.9]. A row's coverage weight is the
fraction of its outcome's slice that lies inside the interval:

```
w = |[F(y−1), F(y)] ∩ [0.1, 0.9]| / (F(y) − F(y−1))
```

If the model is the true distribution, then E[w] = Σ_y |slice_y ∩ [0.1, 0.9]| = 0.8 *exactly*,
because the slices tile [0, 1]. So a correct model scores 80% in expectation at any sales
volume. A test checks this identity exactly for several Poisson means. (In the literature this
is the "non-randomised probability integral transform" of Czado, Gneiting and Held, 2009.)

**The GLM's intervals** come from its predictive distribution of sales: demand
NB(μ, θ) capped at the stock, so `F_Y(k) = F_D(k)` below the stock and 1 from the stock
upwards. The model's own parameters are uncertain too, so the CDF is averaged over 200 draws of
the coefficients from their estimated covariance (the parametric bootstrap):
`F(k) ≈ (1/200)·Σ_j F(k | μ(β_j))`. This widens the intervals of products with little data.

**LightGBM's intervals** use **split-conformal prediction**, which needs no distribution at all:

1. Hold out the last weeks of the training period (the validation slice). Predict them with
   the model fitted before them.
2. Compute a "how wrong was I, in my own units" score for each validation row:
   `s = |y − ŷ| / σ(ŷ)`, with `σ(ŷ) = √(ŷ + φ·ŷ² + ¼)`. This scale is shaped like the
   negative-binomial standard deviation: φ is estimated by moments on the same slice, and the
   ¼ stops σ from reaching zero for products that almost never sell.
3. Take q = the ⌈(n + 1)·0.95⌉-th smallest score. The 95% interval for a new row is
   `[ŷ − q·σ(ŷ), ŷ + q·σ(ŷ)]`, clipped to [0, stock].

If the validation rows and the test rows are **exchangeable** (statistically interchangeable),
this interval covers with probability at least 95%, whatever the true distribution. Time series
are not quite exchangeable, because the test lies later and conditions drift. That is why the
backtest *measures* the coverage instead of trusting the theorem.

#### LightGBM's other choices

- **Poisson objective.** The trees minimise the Poisson deviance
  `2·[y·log(y/ŷ) − (y − ŷ)]`. Its minimiser is the conditional *mean* for any non-negative
  outcome, overdispersed or not, so it targets the same quantity as the GLM. A Tweedie objective
  would add a variance-power knob to tune for no gain in the mean.
- **Early stopping.** Boosting adds trees one by one, and too many trees memorise noise.
  Training stops when the error on the validation slice has not improved for 100 rounds; the
  best round count is kept, and the model is refitted on the whole training period with that
  many trees.
- **Feature importance** is the share of the total "gain" (loss reduction) from the splits on
  each feature, summed per human-readable name ("product (base demand)", "event: Black Friday
  week", ...), so the shares add to 1. It tells you what the trees *use*, not how much a 1% price
  change moves sales. A feature can be important because it is correlated with something else.

#### Why ML can forecast better but explain worse

A GLM is a short formula: `log μ = α_i + ε·log(price) + ... `, so every coefficient is a
statement you can act on ("a 1% price cut sells 2.1% more, 95% CI 1.8 to 2.4"). Its strength is
also its limit: it only knows the shapes you wrote down. Boosted trees discover interactions
and bends by themselves (a holiday that matters only for TVs, a price effect that flattens at
deep discounts), so when the data have such structure they can forecast better. The price is
that the "model" is hundreds of trees. There is no single number for the elasticity, and asking
"what if I change the price" can hit regions where the trees saw no data and simply output a
flat step. For a **pricing** decision you need the causal *slope*, with its uncertainty, which
is what the GLM gives. For a **stock-planning** forecast, the extra accuracy may be worth more.
The app shows both and says which one won on this data.

#### What the tests found (synthetic data, correctly specified model)

The tests generate a market whose truth is known (negative-binomial demand, random price cuts,
promotion weeks, 20-30% of days with tight stock) and fit a stand-in GLM with exactly the right
design. Over 12 independent markets (13,440 test product-days):

| | 80% coverage | 95% coverage | WAPE |
|---|---|---|---|
| GLM (NB, parameter draws) | 79.5% | 95.0% | 45.6% |
| LightGBM (conformal) | 79.9% | 94.8% | 45.9% |
| Seasonal naive | n/a | n/a | 68.3% |

WAPE near 46% sounds large, but it is mostly irreducible: with θ = 4 a product expected to
sell 5 units has a standard deviation of about 3.4 units on any given day. A model that knows
the *true* mean of every row (the "oracle" in the tests) scores the same WAPE. A forecast cannot
predict the dice, only the odds.

#### On the real simulator, with the real forward models

The integration tests (`tests/accuracy/test_acc_simulated.py`) run `run_accuracy` exactly as
the API does: the simulator makes the market, and `fit_drivers` fits the real censored GLM (M2)
on the training cut. The simulator also gives a yardstick that no real dataset has: an
**oracle** that knows the true expected demand λ of every product-day, *including the hidden
daily demand shock u that no model can see*, and the true size θ = 4. Its forecast
E[min(D, S)] is the best anyone could do; what it still misses is pure dice.

**The default simulated market** (200 products, 730 days, the API defaults: 8 test weeks, M2):

| | WAPE | RMSE | bias | 80% / 95% coverage |
|---|---|---|---|---|
| Seasonal naive (same weekday last year) | 86.7% | 4.97 | −16.4% | n/a |
| GLM (M2) | 58.2% | 2.99 | −0.7% | 80.1% / 95.0% |
| LightGBM (Poisson, conformal) | 58.9% | 3.15 | −6.1% | 80.1% / 94.2% |
| Oracle (true λ and θ) | 56.3% | 2.79 | −0.6% | 80.1% / 95.0% |

11,200 test product-days (5 November to 30 December 2025, so Black Friday and the pre-New-Year
rush are in it); 10.3 seconds. With two rolling origins (22,400 product-days, 23.9 s): naive 88.9%, GLM
61.8% (bias −0.3%, coverage 79.9% / 95.0%), LightGBM 62.5% (80.3% / 94.7%), oracle 59.8%.
Where the time goes in one window: fitting M2 1.7 s, the GLM forecast with 200 parameter draws
1.4 s, LightGBM 5.7 s (417 trees after early stopping).

**Ten smaller markets** (40 products, 15 months, 2,240 test product-days each), means with
the range in brackets:

| | WAPE | 80% coverage | 95% coverage |
|---|---|---|---|
| Seasonal naive | 92.3% (87.4-97.0) | n/a | n/a |
| GLM (M2) | 66.1% (63.5-68.3) | 80.2% (79.5-81.1) | 95.1% (94.5-95.8) |
| LightGBM | 67.1% (65.1-70.1) | 80.8% (79.1-83.1) | 95.7% (95.0-97.0) |
| Oracle | 63.8% (61.9-66.2) | 80.1% | 95.1% |

How to read this:

- **The GLM is within 1-5% of the oracle** (3.6% on average). The remaining error is almost
  all noise that no model can remove: a WAPE near 60% is what negative-binomial noise with θ = 4
  on slow sellers looks like.
- **The GLM beat LightGBM in all ten markets**, by about one WAPE point. That is expected here:
  the simulator *is* a log-linear negative-binomial model, so the GLM has the true shape and
  the trees can only approximate it. On real data, with bends the GLM does not know, the trees
  may win; the app reports whichever does.
- **The GLM's intervals are honest** at 80% and 95%, also across sales volumes: on the default
  market its 80% coverage is 79.9%, 80.1% and 80.3% for slow, middle and fast sellers.
  LightGBM's conformal intervals are right *on average* (80.1%) but not per group: 88% for slow
  sellers and 73% for fast ones. That is the "marginal, not conditional" warning below, seen
  for real.
- **The seasonal naive is biased low** (−16%) because it caps last year's *sales*, already
  capped by last year's stock, at this year's stock: capped twice. Without the second cap its
  bias is −2.5%, but its WAPE is worse (100.5% instead of 86.7%), so the cap stays.

**A bug the integration found.** The default config asks for M2, which needs stock data. On
a dataset without stock columns `fit_drivers` does not return "M2 skipped"; it *raises*
("no model could be fitted"), so the accuracy test failed instead of falling back to M1. The
fallback now catches that, and the progress bar no longer jumps back when the second fit
starts. A test runs the real models on a simulated market with the stock columns removed.

---

### Part 2: the reverse model (competitor discounts)

#### Definitions

- **Discount depth** of competitor k on product i, day t: `1 − price/list price`, clipped to
  [0, 1]. If the competitor table has no list price, the reference is that competitor's highest
  price for the product over the previous 28 days. That rule uses only the past, so it cannot
  leak.
- **"Competitor k discounts category c in week w"**: at least one of k's products in c sold at
  least 5% (the threshold, configurable) below list price on at least one day of w. A test
  notice warns when almost every week (or almost none) qualifies, because then there is nothing
  to forecast and the threshold should change.
- **Weeks are anchored on the last data date** (as_of): the last history week ends on as_of,
  and the forecast weeks start the next day. Every history week is complete.

#### The explanatory regression: what drives their discount depth?

The unit is competitor × product × week. The model is

```
depth_kiw = a_ki + Σ_j β_j·x_j,kiw + e_kiw
```

with a **fixed effect** a_ki for each competitor-product pair (its usual depth level), and these
regressors:

| Term | Meaning |
|---|---|
| `weeks_to_event` | weeks to the next retail event, capped at 8 |
| `event_active` | share of the week inside a retail event |
| `event_last_week` | share of *last* week inside a retail event |
| `pre_event:<k>` | share of the week in the 14 days before an event, one slope per competitor |
| `rivals_discount_lag:<k>` | other competitors' depth on the product last week, one slope per competitor |
| `own_discount_lag` | the competitor's own depth on the product last week |
| `our_discount_lag` | our own depth on the product last week |
| `stock_signal` | their out-of-stock share on the product last week |
| `weeks_since_discount` | weeks since their last discount of the product, capped at 26 |
| `season_q2..q4` | quarter of the year |

Every regressor is either lagged or known in advance (the calendar), so nothing on the right is
set *after* the discount it explains. Only *retail* events count (Black Friday, the pre-New-Year
window, Valentine's Day, back to school), because those are what shops plan discounts around.
The per-competitor slopes are what reveal personalities: a **leader** has a large `pre_event`
slope (it discounts before events), a **follower** a large `rivals_discount_lag` slope (it
copies the others a little later).

**Two controls the simulator proved necessary.** The simulator's competitors ignore our prices
and their own stock, so the true `our_discount_lag` and `stock_signal` are 0, and the true
reaction to rivals is 0 for leaders. The first version got this wrong in a way only a known
truth can reveal:

- *Our discount looked like it scared competitors off.* Over ten 60-product markets the
  estimate averaged −0.023 and was "significant" in five of ten (a true null should be rejected
  about once in twenty). The reason is the calendar: shops discount *during* events, so in the
  week after an event our lagged depth is high while the competitors' campaigns have just
  ended, and in the event week it is the other way round. `event_last_week` lets the calendar
  take that pattern. With it (and the next control) the estimate averages −0.009 and is
  rejected once in ten; economically nil, since a 20% discount of ours would move their depth
  by 0.2 percentage points.
- *Leaders looked like followers.* Campaigns last more than a week, so last week's discounts of
  everyone (a leader's own campaign included) predict this week's. Without a control the
  leaders' "reaction to rivals" was significant in 17 of 20 cases. With the competitor's
  **own** last-week depth in the model, `rivals_discount_lag` measures the reaction *beyond
  their own persistence*: Granger's idea of "rivals' past predicts my present beyond my own
  past". Leaders then show a significant reaction in 2 of 20 cases, followers in 20 of 20.

A lagged outcome in a fixed-effects regression has a known small-sample bias (Nickell, 1981),
about −(1 + ρ)/(T − 1) ≈ −0.014 on the `own_discount_lag` slope here (ρ ≈ 0.4, T ≈ 100 weeks),
and less on the other slopes. Small next to the effects being measured.

**Why plain OLS on the depth**, and not a Tobit or a fractional logit? OLS models the average
depth directly, so each β reads as "this much more depth, as a fraction of the price". With
clustered standard errors the inference needs no assumption about the error distribution. A
Tobit assumes a normal latent "desired depth" censored at zero; campaign-style discounting (most
weeks exactly 0, then a block at 10-25%) does not look like that. A fractional logit respects the
[0, 1] range, but its coefficients only become readable after converting them to marginal
effects. The cost of OLS is that fitted values can leave [0, 1], which does not matter for
average effects. The fixed effects are removed by subtracting each pair's mean from y and every
x (the Frisch-Waugh-Lovell theorem says this gives the same slopes as including 800 dummy
columns).

**Clustered standard errors.** OLS's textbook standard errors assume every row's error is
independent. Here they are not: a competitor's pricing habit for a product persists from week to
week, and one market-wide campaign moves many products in the same week. Treating 80,000
correlated rows as 80,000 independent ones would make the intervals far too narrow. The sandwich
formula fixes this by summing the score `x_i·e_i` within each **cluster** before squaring:

```
V_G = c_G · (X'X)⁻¹ [ Σ_g (X_g' e_g)(X_g' e_g)' ] (X'X)⁻¹,   c_G = G/(G−1) · (N−1)/(N−K)
```

We allow correlation along two dimensions at once (Cameron, Gelbach and Miller, 2011):

```
V = V_pair + V_week − V_pair∩week
```

The intersection is subtracted because it was counted twice. Intervals use the t distribution
with min(G_pair, G_week) − 1 degrees of freedom, the usual small-cluster correction. A test
checks the one-way version against statsmodels to 1e-8.

**On the default simulated market** (200 products, 2 years, 20% threshold; Rival A and
Rival D are the leaders, B and C the followers), in percentage points of depth:

| Term | A (leader) | B (follower) | C (follower) | D (leader) |
|---|---|---|---|---|
| `pre_event` | +5.3 [3.6, 6.9] | +1.9 [0.5, 3.3] | +3.3 [1.2, 5.4] | +3.8 [2.2, 5.4] |
| `rivals_discount_lag` (per unit of depth) | 0.07 [0.02, 0.13] | 0.36 [0.25, 0.47] | 0.27 [0.18, 0.36] | 0.00 [−0.03, 0.04] |

and `our_discount_lag` −0.004 [−0.014, 0.007], `stock_signal` −0.0005 [−0.002, 0.001], both
correctly near 0. The leaders discount most ahead of events; the followers too, a little,
because they copy the leaders 2-5 days later, which is often still before the event. The
followers' reactions to rivals (0.36 and 0.27) dwarf the leaders' (0.07 and 0.00). Rival A's
small reaction is
"significant" here: with 200 products the test has the power to see a timing correlation that
is not copying (A and D start their campaigns a different number of days before each event,
so one leader's start predicts the other's). That is the honest limit of a Granger-style
reading, and why the app's note calls it "a timing pattern, not proof of copying".

The notes put these slopes into words. A follower's 0.36 reads as "3.6 points deeper for every
10 points of rivals' discount", and a leader's pre-event slope of 0.053 as "5.3 percentage points
deeper in the two weeks before an event". The depth model's error is also in percentage points,
next to the simple baseline: "off by 1.0 percentage point on average, against 0.9 percentage
points for simply using each competitor's average depth in the category".

**On the synthetic test markets** (`tests/reverse/reverse_data.py`, followers copy 3 days after
a leader, campaigns of about a week) the leaders' pre-event slopes are +3.8 and +4.2 points
with intervals excluding zero, the followers' +1.3 and +0.7. But the followers' reaction to
rivals beyond their own persistence is *not* significant there (+0.06 and −0.02): with a 3-day
lag inside one-week campaigns most of the copying happens within the same week, which a weekly
lag cannot see. The synthetic test therefore checks only the ordering (followers above
leaders), and the significance is tested on the simulator, whose campaigns run for weeks.

#### The forecast: P(discount next week)

Each forecast row is (competitor k, category c, **origin week o**, horizon h), predicting the
target week t = o + h. Its features:

- **State at the origin**, from weeks ≤ o only: did they discount last week, their discount
  share over the last 4 and 13 weeks, weeks since their last discount, last week's depth, the
  share of *other* competitors discounting the category last week, our own depth, and their
  out-of-stock share.
- **Facts about the target week known in advance**: weeks to the next retail event, the share
  of the week inside or just before an event, the season (sin and cos of the week of the year),
  and h.

**Leakage, tested by sabotage.** The leakage test takes a dataset, *scrambles* every competitor
price, stock flag and own sale after some date, rebuilds all features, and checks that the
features of every row whose origin is on or before that date are bit-for-bit unchanged. As a
check on the check, a deliberately leaky feature (last week's stock signal shifted one week into
the future) makes the test fail immediately.

**A leak of a subtler kind, found during development.** The first version also fed "the same
week last year" into the models as a feature. Last year's week exists only for target weeks
a year after the data start, so the column "last year is missing" was really a column "this row
is early in the data". The logistic regression used it as a clock and learned a spurious trend:
in the backtest it predicted a 22% discount rate when the truth was 42%, with a Brier score of
0.204. Removing the feature (last year stays as a *baseline*, not a feature) brought the Brier
score to 0.128. The lesson: a missing-value indicator can smuggle in time.

**The four models.**

- **Base rate**: each cell's historical share of discount weeks, with a Jeffreys prior,
  `(positives + ½)/(weeks + 1)`, so a cell never seen discounting is not given probability
  exactly 0. Otherwise one surprise would cost an infinite log loss.
- **Same week last year**: 0 or 1. It is the classic retail rule of thumb.
- **Logistic regression**: `P(y = 1) = 1/(1 + e^(−x'β))`, with indicators for competitor and
  category and *competitor-specific* slopes for the event and follow-the-rivals features, since
  leaders and followers react to different things. Each competitor also gets its own
  **lead-time profile**: indicators for "an event starts within a week" and "within one to two
  weeks". A slope on "weeks to the event" alone is a straight line, so it cannot say "this shop
  discounts only in the week before an event"; the indicators give each competitor its own
  bump. (Added during integration: on the simulator the logistic model lost to "same week last
  year" on the Brier score in one of ten test markets, 0.061 against 0.056; with the profile it
  won in all ten. Putting last year's week back in as a feature, with the recent rate filling
  the first year, was tried first and made things worse on both kinds of market.) It is fitted
  with a small L2 penalty on standardised columns.
- **LightGBM classifier**: finds such interactions by itself. The number of trees is chosen by
  early stopping on the last fifth of the training weeks.

**The backtest.** Every model is fitted once on rows whose target week ends before the last 12
(by default) weeks, and then forecasts each of those weeks from its own origin. The metrics are
pooled over the horizons 1..H.

#### Scoring probability forecasts

For outcomes y ∈ {0, 1} and forecasts p:

- **Brier score** = mean of (p − y)². It is like RMSE for probabilities. Always saying 50% scores
  0.25; a perfect forecaster scores 0.
- **Log loss** = −mean of [y·log p + (1 − y)·log(1 − p)]. It punishes confident mistakes very
  hard: saying 1% for something that happens costs log(100) ≈ 4.6. A forecast of exactly 0 or 1
  that turns out wrong costs infinity, which the app reports as "none".
- **AUC**: pick a random week they did discount and a random week they did not; the AUC is the
  probability that the model gave the discount week the higher probability (ties count ½). 0.5
  is a coin toss and 1 is perfect ranking. It is computed exactly through the Mann-Whitney rank
  formula `AUC = (R_pos − n_pos(n_pos + 1)/2)/(n_pos·n_neg)`, and a test matches scikit-learn on
  data with many ties.
- **Calibration**: group the forecasts into 10 bins (0-10%, 10-20%, ...). In each bin, the share
  of weeks that really had a discount should be close to the bin's average forecast. "When we
  say 70%, it happens about 70% of the time."

Brier and log loss are **proper scoring rules**: in expectation they are minimised only by
reporting the true probabilities, so they reward calibration *and* sharpness. AUC only measures
ranking: multiply every probability by 0.1 and the AUC does not change, but the forecasts are
now useless as probabilities. That is why the model that makes the forecast is the one with the
**best Brier score** in the backtest. It may honestly be a baseline, if nothing beats it.

**The expected depth given a discount** comes from a ridge regression of the discounted depth
on the same features, fitted on discount weeks only, and clipped to [threshold, 95%].

#### What the tests found (synthetic leader/follower markets)

Over 8 independent synthetic markets (512 test cells each, 36% positive on average):

| Model | AUC (mean, min) | Brier (mean) |
|---|---|---|
| Base rate | 0.50 | 0.232 |
| Same week last year | 0.56 | 0.390 |
| Logistic regression | 0.90 (0.86) | 0.118 |
| LightGBM | 0.91 (0.88) | 0.107 |

"Last year" is weak here because the synthetic events are not annual. Both learned models
halve the base rate's Brier score.

**On the market simulator** (`tests/reverse/test_rev_simulated.py`) the definition mattered a
lot. The default market's categories have about 33 products each, and every shop runs small
random 5-20% promotions. At the first default threshold of 5%, *every* competitor discounted
*every* category in *every* week (100% positive), so there was nothing to forecast: all AUCs
are undefined and every model scores a Brier of 0.000. The app warns and suggests a threshold
from the data: "Over the whole history, a 20% threshold would make 18% of competitor-category
weeks discount weeks" (at 15% it would still be 93%, at 10% 99%). At 20% only real campaigns
count. In the last 12 weeks, which hold Black Friday and the New Year season, that is 45.5% of
the cells. On the default market (576 test cells; 8 seconds):

| Model | AUC | Brier | log loss |
|---|---|---|---|
| Base rate | 0.458 | 0.342 | 0.975 |
| Same week last year | 0.870 | 0.135 | ∞ (a wrong 0-or-1 forecast) |
| Logistic regression | 0.964 | 0.075 | 0.258 |
| LightGBM (chosen) | 0.964 | 0.068 | 0.242 |

And over ten 60-product simulated markets (positive rate 40-49%), mean (range):

| Model | AUC | Brier |
|---|---|---|
| Base rate | 0.54 (0.45-0.61) | 0.351 (0.314-0.376) |
| Same week last year | 0.91 (0.86-0.94) | 0.087 (0.056-0.139) |
| Logistic regression | 0.97 (0.95-0.99) | 0.058 (0.040-0.086) |
| LightGBM | 0.98 (0.96-0.99) | 0.051 (0.031-0.068) |

Both learned models beat both baselines on AUC *and* Brier in every one of the ten markets.
"Same week last year" is a strong baseline on the simulator, because its holidays repeat every
year and each leader keeps the same lead time; it is the one to beat.

**The holdout's season matters.** The same markets cut after 560 days (test weeks April to July,
no big retail event) have a positive rate near 0% at the 20% threshold: there is nothing to
forecast in a quiet quarter. That is why the tests use the full two years, whose last 12 weeks
contain Black Friday and the New Year season.

---

### What can go wrong

- **Leakage** through a feature, a scaler fitted on all rows, or a "regular price" computed
  from the whole history. The defences are features built only from backward-looking windows,
  the perturbation test, and fitting everything (scalers, imputation means, base rates) on
  training rows only.
- **One lucky window.** Eight weeks that include Black Friday can flatter or punish a model. Use
  rolling origins for a fairer average.
- **Coverage is marginal, not conditional.** 95% overall can hide 85% on fast sellers and 99% on
  slow ones. It happens on the default simulated market: LightGBM's conformal 80% intervals
  cover 80% overall but 88% for slow sellers and 73% for fast ones. Their width scales with the
  forecast, which helps, but they do not guarantee per-product coverage. The GLM's model-based
  intervals are 80% in each group, because its variance formula is the true shape here.
- **Distribution shift.** Conformal and model-based intervals assume the future resembles the
  past. A new competitor or a market crash breaks that, and coverage will drop. The backtest is
  how you notice.
- **Conditional vs. real forecast.** The accuracy test feeds the models the true future prices.
  Real forecasting accuracy will be worse, because the inputs must be forecast too.
- **Definition sensitivity.** "At least one product discounted in the week" becomes almost
  always true in large categories with frequent small markdowns. This happens on the simulator
  at 5%. Then raise the threshold. The app warns when the positive rate is above 95% or below
  5%, and suggests the threshold whose share of discount weeks is closest to one half.
- **The regression is descriptive.** The per-competitor slopes describe *when* each competitor
  discounts. "Rivals discounted last week, so they discounted" is a pattern, not proof of
  copying, because both may react to something we do not observe. On the simulator, a
  leader's reaction is "significant" in 2 of 20 cases (and on the default market) for exactly
  this reason: two leaders with different lead times look like one following the other.
- **Missing controls create fake effects.** Without `event_last_week`, our own discount looked
  like it made competitors cut *less* (significant in five of ten markets, truth 0); without
  the competitor's own lag, leaders looked like followers. Only a market with a known truth can
  show this; on real data you would never know.
- **A quiet holdout tells you little.** If the test weeks contain no event, the positive rate
  can be near 0 and the metrics are noise. Use a longer holdout or check when the test weeks
  are.
- **The first default threshold (5%) was degenerate on the default simulated market.** Because
  of that finding the default is now 20%, where only real campaigns count. The app still warns
  (and suggests a threshold from the data) if a user picks a threshold that makes almost every
  week, or almost no week, a discount week.

---

### How to explain this in an interview

> "To measure accuracy I used a time-based backtest: fit on everything before the last eight
> weeks, forecast those weeks, optionally with several rolling origins, never a random split,
> because that leaks the future. I compared a seasonal-naive baseline, the GLM and LightGBM with
> a Poisson objective on the same inputs. Sales are censored by stock, so instead of dropping
> stockout days, which would select on high demand, every model forecasts expected sales. For
> the negative binomial, E[min(D, S)] has a closed form through a partial-mean identity.
> Besides WAPE, RMSE and bias, I checked whether the 80% and 95% intervals really cover 80% and
> 95%. Because sales are integers I used PIT-weighted coverage, which is exactly nominal for a
> correct count model; LightGBM's intervals are split-conformal. On the simulated market, with
> the real censored GLM fitted on the training cut, the GLM's WAPE was 58% against 87% for the
> seasonal naive and 59% for LightGBM, only 3% above an oracle that knows the true demand and
> even the hidden daily shock, and its intervals covered 80.1% and 95.0%. The trees can
> forecast as well on real data, but only the GLM gives an elasticity with a confidence
> interval, which is what a pricing decision needs."

> "For competitors, I first explain their discount depth with a fixed-effects regression with
> two-way clustered standard errors. Per-competitor slopes on 'the two weeks before an event' and
> 'rivals' discounts last week' separate leaders from followers. Then I forecast the probability
> that each competitor discounts each category in the coming weeks, with features computed only
> from what was known at the forecast origin. A sabotage test scrambles all data after an
> origin and checks the features do not move. I compare logistic regression and LightGBM against
> the base rate and 'same week last year', choose by Brier score because it is a proper scoring
> rule, and show calibration. On the simulator both reach an AUC of about 0.96-0.98 against
> 0.91 for 'same week last year', with a Brier score about a third lower. The simulator also
> caught two fake effects in the regression, which I fixed with a lagged event control and the
> competitor's own lag: without them our own discounts seemed to scare competitors off, and the
> leaders looked like followers."

**Likely follow-up questions:**

- *Why not MAPE?* It divides by zero on days with no sales; WAPE divides by total sales.
- *Why choose by Brier and not AUC?* AUC ignores calibration; Brier rewards honest
  probabilities.
- *What does 95% coverage of 90% mean?* The intervals are too narrow: the model is
  over-confident, usually because a source of variance (parameter uncertainty, drift, missing
  features) is ignored.
- *Is conformal prediction valid for time series?* Only approximately. The guarantee needs
  exchangeability, so I measure the coverage on a later window rather than assume it.
- *How do you know the GLM's error is not a modelling failure?* On simulated data an oracle
  that knows the true expected demand scores 56% WAPE; the GLM scores 58%. The rest is noise.
- *Does "rivals discounted last week" prove copying?* No. It is Granger-style predictability
  beyond the competitor's own past; a shared calendar can produce it, as two leaders with
  different lead times do on the simulator.
