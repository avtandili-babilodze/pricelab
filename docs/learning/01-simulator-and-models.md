## Part 1: the market simulator, the forward models (M0-M4) and the Monte Carlo proof

### What was built, in one paragraph

A **market simulator** that produces two years of daily sales, prices, stock and competitor
prices for an electronics shop, from parameters we choose and therefore *know*. A **feature
builder** that turns any table of "this product, this day, this price, these competitors, this
stock, these events" into the columns of a regression. A **ladder of five demand models**, from a
deliberately naive one (M0) to one that corrects for stockouts and for prices that react to
demand (M4). And a **Monte Carlo study** that re-simulates hundreds of markets, refits every
model and measures how often each one finds the truth. It is the same discipline as checking a
slot game's RTP by simulating millions of spins: if the method is right, the long-run average
must land on the known answer, and the error bars must be honest.

Code: `backend/pricelab/sim/`, `features/`, `models/forward/`, `montecarlo/`. Results of the
default study: `docs/results/montecarlo-default.json` (and `montecarlo-combined.json`).

---

### 1. The simulator (`sim/`)

#### 1.1 The demand equation

For our shop, product *i* in category *c*, on day *t*:

```
log λ_it = α_i                         product's base demand
         + s_dow(t) + s_c(t)            day of week, yearly cycle of the category
         + Σ_e h_e · E_e(t)             holidays and retail events (with build-up)
         + ε_c · log(p_it / p̄_i)        own price (elasticity ε_c < -1)
         + κ_c · log(q_it / p̄_i)        cheapest in-stock competitor price q
         + ρ · share_oos_it             share of competitors out of stock
         + u_it                         demand shock: u_it = φ u_i,t-1 + η_it,  η ~ N(0, σ²)

demand_it ~ NegativeBinomial(mean λ_it, size θ)      Var = λ + λ²/θ
sales_it  = min(demand_it, stock_it)                  stockouts hide demand
```

- `α_i`: cheap items sell more. log base demand = log 6 − 0.8·log(p̄/100) + noise, so a
  40 GEL kettle sells about 12 a day and a 2,500 GEL TV about 0.5.
- `s_c(t) = A_c cos(2π(t − t_c)/365.25)`: air conditioners peak in July with a big amplitude
  (0.4 on the log scale, i.e. ±50%), other categories get a small random cycle.
- `E_e(t)`: the event *exposure* (section 2.2). Black Friday (+0.70 on the log scale, i.e.
  ×2.0) and the pre-New-Year window (+0.45) are large; New Year's Day itself is −0.20 (shops
  are quiet), Easter −0.10, Women's Day +0.12. `holiday_strength` multiplies all of them.
- The negative binomial is drawn as a **gamma-Poisson mixture**: `G ~ Gamma(θ, 1/θ)`,
  `demand ~ Poisson(λ·G)`. Every customer-day has its own random "busyness" G with mean 1, which
  is exactly what makes real counts more spread out than Poisson counts.
- `u_it` is an AR(1) shock: weeks of unexplained strong or weak demand. Nobody in the data sees
  it. It is the villain of the endogeneity story.

#### 1.2 Stock and censoring

The shop runs an **(s, S) policy**: each evening, if stock on hand plus stock on order is at or
below the reorder point *s*, it orders up to *S*; the order arrives 3-9 days later. Lower *s*
means more stockouts. The levels were **calibrated by simulation**:

| `stockout_level` | target share of sold-out product-days | measured (8 markets) |
|---|---|---|
| none | 0 (stock never binds) | 0 |
| low | 2-4% | 2.8% |
| medium | 5-10% | 7.8% |
| high | 15-25% | 21.8% |

On a sold-out day we see `sales = stock`, but demand could have been anything at or above that.
That is **censoring**, like a speedometer that stops at 120: a reading of 120 means "at least
120".

#### 1.3 How every shop prices (what makes naive methods fail)

Our regular price is `R_it = p̄_i · exp(τ·k_it + γ·u_it)` and the selling price is
`R_it · (1 − D_it)`:

1. **Seasonal discounts** `D`: during Black Friday week and the pre-New-Year window most products
   are discounted 8-30%, exactly when demand is high anyway (the omitted-variable trap).
2. **Reaction to demand shocks** `γ·u_it`, with `γ = 0.1 · price_endogeneity`: the shop raises
   its price when demand is unexpectedly strong and cuts it when sales are slow. With
   `price_endogeneity = 0` this term is gone and the price is independent of `u` (a test checks
   `corr(price, u) ≈ 0`, measured |corr| < 0.02).
3. **Cost pass-through** `τ·k_it`, `τ = 0.8`: `k_it` is a supplier-cost shock that jumps to a new
   N(0, cost_shock_sd²) level about every 60 days. It moves our price but **never enters demand**:
   that is what makes it a valid instrument for M4.
4. **Clearance**: about once a year a product gets an oversized "bulk deal" delivery and is
   discounted 10-25% for 2-3 weeks. The deal arrives at random, not because sales were slow, so
   it does not leak `u` into the price.
5. **Competitors**: each has a price level, its own repricing and promotions, and
   out-of-stock *spells* (a Markov chain with mean spell length 4 days and the configured average
   out-of-stock rate). **Leaders** discount 4-10 days *before* the big events; **followers** copy
   the leaders' discounts 2-5 days *later* (a test finds the follower-leader cross-correlation
   peaking at a lag of 2-5 days). Competitors never react to *our* price.

Short random promotions (about one every 40 days per product, 10-25% off) add exogenous price
variation. On the default market about 20% of product-days are discounted.

**Design choice worth defending:** every discount trigger is independent of `u`. Otherwise
`price_endogeneity = 0` would not really switch endogeneity off, and the "censoring" scenario
would secretly contain an endogeneity problem too. The first version of the "no stockouts" mode
had exactly such a leak (an emergency top-up that looked at the same day's demand, so a low
recorded stock meant "nobody came that day"); the Monte Carlo exposed it as a low-stock
coefficient running off to −10, and it was fixed.

#### 1.4 The truth and a strong consistency test

`truth.json` records every true parameter (ε_c, κ_c, h_e for every event in the data, ρ, θ, φ,
σ, the day-of-week effects, the competitor personalities, and in `extra` the seasonal Fourier
coefficients and the zero effect of the low-stock flag). One test takes the published tables,
rebuilds the regression columns with the *models'* feature code, subtracts the true effects from
`log λ`, and checks that what is left is an AR(1) process with the configured φ = 0.6 and
σ = 0.15. That only works if the simulator and the models define every feature identically
(events with build-up, seasonality, the cheapest-competitor rule).

---

### 2. Features (`features/`)

All models predict from the same **scenario table** (`models/demand.py`), so a model can answer
"what if the price were 10% lower next Black Friday?" with exactly the columns it was fitted on.

#### 2.1 The typical price p̄_i, and why its exact choice does not matter

`p̄_i` = median `original_price` over the training history (on real data without list prices,
the median selling price). Every model has a **product fixed effect** α_i, and

```
ε · log(p / p̄) = ε · log p − ε · log p̄
```

so a different `p̄` only moves the product's intercept. The elasticity is learned from how sales
change *within* a product when its price changes, never from comparing a kettle with a TV.

#### 2.2 Events with build-up

People shop *before* Black Friday too. With build-up length B (7 days for Black Friday,
pre-New-Year and back-to-school, 3 for Valentine's, 0 for public holidays):

```
E_e(d) = 1                 on the event's days
       = 1 − k / (B + 1)   k days before the next event day (k = 1..B)
       = 0                 otherwise
```

One coefficient `h_e` covers the whole profile. A scenario's `events` column decides the event
days themselves (so a what-if can add or remove an event); the ramp comes from the stored
calendar, which is extended 400 days into the future for the built-in Georgian calendar.

#### 2.3 Everything else, and graceful degradation

Discount depth, competitor price gap, competitor out-of-stock share, a low-own-stock flag
(`0 < stock ≤ max(1, 2 × typical daily sales)`), day of week, and per-category yearly Fourier
terms `sin(2πkt/365.25), cos(2πkt/365.25)`, k = 1, 2 (a shifted cosine is exactly a combination
of the k = 1 pair, so the simulator's seasonality is representable).

Missing inputs switch terms off, each with a plain-English notice: no competitor table → no
competitor terms; no stock → no censoring and no low-stock term; weekly data → no day of week;
less than a year of history → no yearly cycle. Terms with no variation, exactly collinear with
earlier ones once product effects are removed (checked with a QR decomposition of the
within-product columns), or active only on days that sold nothing (a coefficient that would run
off to −∞, "separation") are dropped and reported.

---

### 3. The models (`models/forward/`)

#### 3.1 Reading a log-link model

All of M1-M4 have the form `log E[demand] = α_i + x'β`. So:

- a coefficient on `log price` is an **elasticity**: `∂ log μ / ∂ log p = ε`. With ε = −2.2,
  a 1% price cut gives about +2.2% demand; a 10% cut gives `0.9^−2.2 − 1 = +26%`.
- a coefficient `h` on an indicator is a **multiplicative lift**: `exp(h) − 1`. Black Friday's
  h = 0.70 means `exp(0.70) − 1 = +101%` at equal prices. The app reports this as `effect_pct`
  with the interval transformed the same way.

#### 3.2 M0, the trap: OLS of log(1 + sales) on log price

It pools every product and day and has no controls. It fails in three ways at once: it compares
cheap products (which sell a lot) with expensive ones (which sell little), it gives discounts the
credit for holiday demand (discounts happen in Black Friday week), and `log(1 + y)` squashes
counts. On the default study it estimated about −0.40 whatever the true elasticity (−1.5 to
−2.8): off by 79%, and its (narrow, "robust") intervals never contained the truth. Robust
standard errors protect against noise of the wrong shape, not against bias.

#### 3.3 M1: negative-binomial GLM with product effects

Why not ordinary least squares on log sales? Sales are **counts** with many zeros (`log 0`
does not exist), their variance grows with the mean (heteroskedasticity), and
`exp(E[log y]) ≠ E[y]` (Jensen's inequality), so predictions in units come out biased. A
**generalised linear model** models the mean directly: `log E[y] = x'β` (the "log link") with a
count distribution. The Poisson distribution forces Var = mean; real sales are more variable, so
the **negative binomial (NB2)** adds one parameter θ: `Var = μ + μ²/θ`.

**Maximum likelihood.** Choose the parameters that make the observed data most probable:
maximise `ℓ(β) = Σ log P(Y = y_it | β)`. For NB2 per observation:

```
ℓ = lnΓ(y+θ) − lnΓ(θ) − lnΓ(y+1) + θ log(θ/(θ+μ)) + y log(μ/(θ+μ))
∂ℓ/∂η = θ(y − μ)/(θ + μ)            (η = log μ)
∂²ℓ/∂η² = −θμ(y + θ)/(θ + μ)²
```

**Newton's method** climbs the log-likelihood with the gradient g and Hessian H: `step = −H⁻¹g`,
with a line search so every step goes uphill. With 200 products the parameter vector has ~260
entries, but each row touches only one product effect, so H is an "arrowhead": a diagonal block
for the product effects plus a small dense block. Eliminating the diagonal block (the Schur
complement) makes each Newton step cheap: the full ladder M0-M4 on 200 products × 730 days
(146,000 rows) fits in about 6 seconds: 3-5 Newton iterations per likelihood (M2 and M4 start
from the previous rung's estimates). Game-dev analogy: it is like a physics solver exploiting the
sparsity of a contact graph instead of inverting one giant matrix.

**Clustered standard errors.** Days of the same product share the persistent shock `u`, so they
are not independent; pretending they are makes intervals too narrow. The **sandwich**

```
V = H⁻¹ (Σ_g U_g U_g') H⁻¹ · G/(G−1),     U_g = sum of the score over product g's rows
```

measures the variability from whole products ("clusters") and stays valid whatever the
correlation within a product. A category's elasticity is informed only by that category's ~10
products, so its interval uses a t distribution with (products in the category − 1) degrees of
freedom instead of 1.96: with few clusters the variance estimate itself is noisy.

M1 has every control, but it still reads **sales as demand**.

#### 3.4 M2: the censored likelihood (stockouts)

On a sold-out day the observation says only "demand ≥ c" (c = units sold = stock). So its
likelihood term is the **tail probability**:

```
ℓ = log P(Y ≥ c) = log I_x(c, θ),     x = μ/(θ + μ)
```

(I is the regularised incomplete beta function: the NB tail identity.) Its derivative has a
beautiful closed form:

```
∂ log P(Y ≥ c) / ∂ log μ = c · P(Y = c) / P(Y ≥ c)
```

(in the Poisson limit this is the familiar `d/dμ P(Y ≥ c) = P(Y = c − 1)`). A day with zero stock
gives `P(Y ≥ 0) = 1`: no information at all, correctly. The derivative in θ has no closed form,
so it uses central finite differences of these exact expressions; tests check every analytic
derivative against finite differences and the tail against `1 − Σ_{y<c} P(y)`. Far in the tail
(stock far above demand, P ≈ 10⁻¹⁰⁰⁰) the incomplete beta underflows, and the geometric bound
`P(Y ≥ c) ≈ P(Y = c)/(1 − r)`, `r = x(c + θ)/(c + 1)`, keeps the numbers finite.

**What censoring does to M1.** Sell-outs cluster on promotion and event days, the days with the
lowest prices and the biggest crowds. Capped sales make those days look weaker, so M1
underestimates the Black Friday lift (0.39 instead of 0.70 in the Monte Carlo, interval coverage
0%), underestimates the elasticities (by 14% on average), and "discovers" that low stock cuts
sales by 17% (`exp(−0.18) − 1`) when the true effect is zero: low stock does not scare customers
away, it just hides how many came. M2 finds all three correctly.

#### 3.5 Omitted-variable bias and endogeneity

**Omitted-variable bias** in one line (linear case): if the truth is `y = βx + γz + e` and you
leave out z, you estimate `β + γ · cov(x, z)/var(x)`. Discount (x) and holiday (z) move together,
so the discount takes the holiday's credit. The cure is to measure z and include it, which M1-M4
do.

**Endogeneity** is the same disease with an unmeasurable z: the demand shock `u`. If the shop
prices up when demand is strong, high prices and high demand go together and the elasticity is
pulled toward zero. No amount of controls helps, because nobody records `u`. In the endogeneity
scenario M1, M2 and M3 are all off by about 20% with roughly 50% coverage.

**This is why PLAN 7.6 needs a precise reading.** It says "M2 (and M4) unbiased", but M2 only
fixes censoring; it cannot fix endogeneity. So the claim is checked **per scenario** (the
`ValidationScenario`s of the contract):

| Scenario | Settings | Expected unbiased | Expected biased |
|---|---|---|---|
| censoring | stockouts high, price_endogeneity 0 | M2, M3, M4 | M0, M1 |
| endogeneity | no stockouts, price_endogeneity 1 | M4 | M0, M1, M2, M3 |
| combined | stockouts high, price_endogeneity 1 | M4 | M0-M3 |

#### 3.6 M4: instrument and control function

An **instrument** is something that moves the price but has no other route to demand. Supplier
cost is the classic one: it changes our price (pass-through), and customers do not know or care
what we paid. (Assumption, stated honestly: cost shocks are unrelated to demand shocks. In the
simulator that is true by construction; on real data it has to be argued.)

The textbook tool, two-stage least squares, is for linear models. Demand here is a count model
*and* censored, so M4 uses a **control function** (Rivers-Vuong / Petrin-Train):

1. **First stage**: OLS of log price on log cost plus every exogenous control, with product
   effects. The residual `v_it` is "the part of today's price that cost and the calendar do not
   explain": it contains the shop's reaction to `u`. Strength check: the first-stage F statistic
   (default market: a 10% cost rise moves our price by 8.1%, F ≈ 7,100; below 10 would be a
   *weak instrument* and gets a warning).
2. **Second stage**: M2's censored likelihood with `v_it` added as a regressor. Given `v`, the
   remaining price variation comes from cost shocks only, so the elasticity is clean. The
   coefficient λ on `v` is itself evidence: λ > 0 means the shop priced up into strong demand.

**Standard errors for a generated regressor.** `v` is estimated, and ignoring that makes the
intervals too narrow. Both stages are written as one stacked system of estimating equations;
its sandwich gives corrected cluster scores

```
s̃_g = U_g − A21 A11⁻¹ g1_g
```

where `g1_g` are product g's first-stage scores, `A11 = −W̃'W̃` and `A21 = ∂U/∂π` (how the
second-stage score moves when the first-stage coefficients move). This is the **Murphy-Topel
correction in its stacked form, clustered by product**; chosen over a bootstrap because it is
exact to first order and costs milliseconds instead of hundreds of refits, which matters inside a
Monte Carlo with 300 markets.

**Predictions: the average structural function.** In a what-if the shop *sets* the price, so the
right demand is `E_u[μ(p, x, u)]`, averaged over all shocks, not the demand conditional on the
shock that happened to come with a historical price. With the control function that is

```
μ(p, x) = exp(α_i + x'β) · mean_k exp(λ · v_k)
```

averaged over a stored sample of first-stage residuals. Plugging in an observed `v` would answer
a different question ("what was demand on that day given what we know about its shock").

M4 is skipped (with a reason) when cost never changes within a product: the product effects would
absorb it and nothing would be left to instrument with.

#### 3.7 M3: empirical-Bayes shrinkage

Six category elasticities, each estimated with its own noise. Think of rating a new player who
has played three games: you pull their score toward the league average, more strongly the fewer
games they played. M3 does that for categories:

```
model:   estimate_c ~ N(ε_c, s_c²),   ε_c ~ N(μ, τ²)
τ² (DerSimonian-Laird):  w = 1/s², Q = Σ w (y − ȳ_w)²,  τ² = max(0, (Q − (C−1)) / (Σw − Σw²/Σw))
mean:    μ̂ = Σ w*y / Σ w*,  w* = 1/(s² + τ²)
shrunk:  ε̃_c = (1 − B_c) y_c + B_c μ̂,    B_c = s_c² / (s_c² + τ²)
variance (Morris): V_c = s_c²(1 − B_c) + B_c² Var(μ̂) + 2 B_c² (y_c − μ̂)² / (C − 3)
```

The last two variance terms are the honest part: they admit that μ and τ² were estimated, not
known. Shrinkage trades a little bias for extreme categories (air conditioners, the least elastic,
are pulled −0.13 toward the average in the study) for lower error on average (Stein's paradox; a
test shows at least 20% less total squared error on synthetic categories). How hard it pulls
depends on the data: on the default 200-product market the categories are well measured and
differ a lot (τ ≈ 0.56), so the pull is 1-3%; on the 60-product markets of the Monte Carlo
(about 10 products per category) it is 5-50%.

#### 3.8 Error bars on demand levels: the product effect's own noise

What-if and Best price show "next week this product sells 31 units (26 to 37)". That interval
comes from the parametric bootstrap: draw the parameters from N(estimate, covariance), predict
`Σ_t exp(α_i + x_t'β)` for each draw, take the 2.5% and 97.5% points. So the covariance must
describe two kinds of error honestly: the **shared** coefficients β (season, events, prices,
competitors), common to all products, and the product's **own level** α_i.

**Gap 1 (fixed earlier): the sandwich cannot see α_i's own noise.** At the estimate, the
first-order condition makes the sum of product i's scores exactly zero (that is how α̂_i is
chosen). The cluster sandwich is built from those per-product score sums, so for α_i it sees
nothing but the part passed on from β. The fix was to measure the noise of that sum from the
product's own days:

```
Var(α̂_i) ≈ HAC_i / D_i²
HAC_i = γ_0 + 2 Σ_{l=1..L} (1 − l/(L+1)) γ_l     (Newey-West, Bartlett weights, L = 14 days)
γ_l   = Σ_t s_t s_{t−l}  over product i's days,   s_t = ∂ℓ_t/∂η_t,   D_i = Σ_t −∂²ℓ_t/∂η_t²
```

The lag terms are there because the demand shock u persists (φ = 0.6), so neighbouring days'
scores are correlated. Level coverage went from 63% to 90% on the default market.

**Gap 2 (this fix): the HAC estimate is itself a little too small and noisy.** 90% was still
short of 95%, so each miss was split in two, using the simulator's truth: the error caused by the
shared coefficients (re-fit α_i with every shared coefficient at its true value; the rest is the
shared part) and the product's own error. Over 20 default markets (4,000 product windows, M4):

| Part of the error | Realised error / claimed sd | Verdict |
|---|---|---|
| shared coefficients | sd 0.99 across products; per market, sd 0.91 across 20 markets | honest |
| own level, plain HAC | sd 1.065 | about 13% too little variance |
| own level, simulator's demand *before* the stock cap | sd 1.056 | stockouts are not the main cause |
| own level, the exact variance from the true shock process | sd 1.019 | so the HAC estimate is the cause |

Seed 42, the market in the test, was simply the worst of the 20 (after the fix, tied worst): its
shared coefficients were off by about one standard error in the same direction for every product
(that costs about 3 points of coverage on one market; averaged over markets it cancels). The
average over markets was 93.8%.

Things that looked like suspects and were ruled out with numbers:

- **The NB size θ held fixed in the draws.** Its effect on α_i (through the censored days) is
  about a millionth of α_i's own variance: θ and the mean parameters are nearly orthogonal.
- **Too short a bandwidth.** The scores are only weakly autocorrelated (lag-1 correlation 0.03:
  the NB noise dwarfs the shock day to day), so the long-run variance is only about 9% above the
  one-day variance and 14 lags capture almost all of it. Longer windows made things *worse*
  (30, 60, 120 lags: z sd 1.09, 1.15, 1.27), and the Andrews data-driven bandwidth picks about
  1.4 lags (z sd 1.07).

**Why the HAC comes out small.** Two finite-sample effects, both standard:

1. *Demeaning.* The scores used are residuals that sum to exactly zero. Each estimated
   autocovariance is then too small by about Ω/n (Ω the long-run variance, n the days), and a
   Bartlett window of width M = L + 1 adds up about M of them: a relative bias of about −M/n
   (−2% for M = 15, n = 730). This is also why longer windows shrink it further.
2. *Noise.* The HAC is an estimate with relative variance about (4/3)·M/n (2.7% here). Dividing
   an error by a noisy standard error gives a ratio with fatter tails than a normal, like a t
   distribution instead of a z.

**The fix: fixed-b critical values** (Kiefer and Vogelsang 2005). Treat b = M/n as a fixed share
of the sample, and the t ratio has a known limit whose 97.5% point, for the Bartlett kernel, is

```
c(b) = 1.96 + 2.9694 b + 0.4160 b² − 0.5324 b³
```

For b = 15/730 = 0.021, c = 2.021 instead of 1.96. The bootstrap draws from a normal, so the
correction goes into the variance: `Var(α̂_i) = (c(b)/1.96)² · HAC_i / D_i²`, a factor of 1.063
(standard error +3.1%). It is not a tuning knob: it follows from M and n, grows for short
histories (1.13 for one year, 1.52 for 100 days) and vanishes for long ones. A direct simulation
of the mean of 730 white-noise values gives 2.010 for this c, so the formula is, if anything, a
touch cautious.

Results:

| Check | Plain HAC | With fixed-b |
|---|---|---|
| synthetic NB + AR(1) shock, 1 year, 6,000 product effects | 93.8% (z sd 1.046) | 95.2% (0.984) |
| simulator's pre-cap demand, own level only, 4,000 products | 93.7% (1.056) | 94.5% (1.024); exact variance: 94.6% |
| default market seed 42, M4 7-day level (the test) | 90.0% | 92.0% |
| 20 default markets, M4 7-day level | 93.8% (z sd 1.025) | 94.4% (z sd 1.002) |
| 20 default markets, M2 7-day level | 88.4% | 89.3% |

The intervals got about 2% wider. M2 stays below 95% for a different reason: its price effect is
biased by the price endogeneity of the default market, which is what M4 is for. Elasticities,
price-change effects and the Monte Carlo are untouched: the correction only touches α_i's own
variance, and changes of a product's demand cancel α_i out.

What is left, honestly:

- **One market is not many.** All products of a market share the same coefficient errors, so one
  market's level coverage swings: 92% to 97% across the 20 markets with the fix.
- **The 300-draw percentile interval** is about half a point too narrow (numpy's default
  quantile pulls the 2.5% and 97.5% points inward); normal intervals from the same covariance
  cover 95.2% over the 20 markets.
- **Stockouts add a small level bias** (the estimate is about 0.2% low): stock runs out after
  strong demand and the shock persists, so sold-out days are not quite random (the same reason
  the low-stock flag picks up a small spurious effect, section 4.3).

Game-dev analogy: you estimate a slot's RTP from one long correlated session and its error bar
from the same session's residuals. The residuals are already centred on your estimate, so they
understate the spread a little, and the error bar itself is noisy. Fixed-b is the correction
table that says "with this much smoothing on this much data, use 2.02, not 1.96".

---

### 4. Monte Carlo validation (`montecarlo/`)

#### 4.1 The three numbers

For a parameter with true value β and estimates b_1..b_R from R simulated markets:

```
bias     = mean(b_r) − β                 (does it aim at the right place?)
RMSE     = sqrt(mean((b_r − β)²))         (how far off is a typical estimate? bias² + variance)
coverage = share of markets whose 95% interval contains β
```

**Why coverage matters.** A 95% interval is a promise: "in 95 of 100 markets like this one, the
truth is inside". An estimator can be unbiased and still lie about its precision (clustering
ignored → intervals too narrow → coverage 80%). In RTP terms: the average payout is right, but
the confidence interval printed on the certificate is wrong. Coverage is the test of the error
bars, bias is the test of the aim.

**Pass criteria** (PLAN 7.6, averaged over the six own-price elasticities): a model theory calls
unbiased passes with mean coverage in [90%, 98%] and mean |relative bias| ≤ 5%; any other model
"passes" when it is visibly biased: mean |relative bias| ≥ 10% or coverage ≤ 80%. (Studies with
fewer than 50 markets widen both bands by two Monte Carlo standard errors.) Each market gets its
own seed from `(seed, scenario, index)`; markets run in parallel processes and the result does
not depend on how many.

#### 4.2 Results of the default study

`ValidationConfig` defaults: 100 markets per scenario, 60 products × 365 days, all models; plus
the same for the combined scenario. Runtime on this 16-core machine: 43 s and 26 s. **Every check
passed.** No fit failed.

| Scenario | Model | Expected unbiased | Mean abs. relative bias | Mean coverage | Passed |
|---|---|---|---|---|---|
| censoring | M0 | no | 79.4% | 0.0% | yes (biased) |
| censoring | M1 | no | 13.6% | 69.7% | yes (biased) |
| censoring | M2 | **yes** | **1.2%** | **92.3%** | yes |
| censoring | M3 | **yes** | **3.7%** | **93.2%** | yes |
| censoring | M4 | **yes** | **1.4%** | **96.0%** | yes |
| endogeneity | M0 | no | 73.7% | 0.0% | yes (biased) |
| endogeneity | M1 | no | 20.3% | 49.8% | yes (biased) |
| endogeneity | M2 | no | 20.3% | 49.8% | yes (biased) |
| endogeneity | M3 | no | 19.0% | 51.8% | yes (biased) |
| endogeneity | M4 | **yes** | **0.9%** | **94.5%** | yes |
| combined | M0 | no | 79.5% | 0.0% | yes (biased) |
| combined | M1 | no | 31.6% | 33.5% | yes (biased) |
| combined | M2 | no | 21.2% | 52.2% | yes (biased) |
| combined | M3 | no | 19.6% | 52.0% | yes (biased) |
| combined | M4 | **yes** | **1.5%** | **95.8%** | yes |

Per category (bias / RMSE / coverage of the own-price elasticity):

| Category (truth) | censoring M1 | censoring M2 | censoring M4 | endogeneity M2 | endogeneity M4 |
|---|---|---|---|---|---|
| TVs (−2.2) | +0.36 / 0.43 / 75% | +0.05 / 0.24 / 93% | +0.03 / 0.28 / 99% | +0.42 / 0.46 / 54% | +0.00 / 0.25 / 95% |
| Fridges (−1.6) | +0.19 / 0.35 / 84% | +0.01 / 0.29 / 88% | −0.01 / 0.31 / 93% | +0.41 / 0.47 / 63% | −0.00 / 0.27 / 97% |
| Washing machines (−1.8) | +0.22 / 0.34 / 84% | +0.00 / 0.22 / 94% | −0.02 / 0.28 / 98% | +0.38 / 0.44 / 61% | −0.03 / 0.27 / 96% |
| Air conditioners (−1.5) | +0.10 / 0.29 / 91% | −0.05 / 0.27 / 92% | −0.07 / 0.32 / 95% | +0.38 / 0.44 / 61% | −0.03 / 0.29 / 95% |
| Small kitchen (−2.8) | +0.51 / 0.55 / 24% | +0.01 / 0.13 / 94% | −0.01 / 0.21 / 96% | +0.42 / 0.44 / 13% | +0.01 / 0.23 / 92% |
| Phones (−2.4) | +0.40 / 0.46 / 60% | +0.01 / 0.21 / 93% | −0.01 / 0.27 / 95% | +0.39 / 0.43 / 47% | −0.03 / 0.26 / 93% |

Other parameters (censoring scenario): M2's Black Friday lift 0.694 (truth 0.70, coverage 94%),
pre-New-Year 0.441 (0.45, 96%), ρ 0.399 (0.40, 95%), low-stock effect +0.004 (0, 96%), cross
effects mean |relative bias| 2.0% with 96% coverage; M1 got 0.392 / 0.273 / 0.33 / −0.181 with
coverage 0% / 2% / 78% / 0%. In the endogeneity scenario M4's event lifts are on target (0.703,
0.456) while M2 overstates them by about 0.05 (the endogenous price leaks into the event terms).

Notice the price of M4's correction: its RMSE is often *larger* than M2's under censoring
(0.28 vs 0.24 for TVs). An instrument throws away all price variation except the cost-driven
part, so it is less precise. Unbiased-but-noisier is the right trade only when endogeneity is
real; that is why the app shows both.

#### 4.3 Honest limits found along the way

- **The low-stock flag is not perfectly exogenous.** Stock runs low after strong demand, and
  demand shocks persist (φ = 0.6). On full-size default markets (200 × 730, price_endogeneity
  0.5, 32 replications) M2 and M4 put its effect at about +0.013 (truth 0) with 84% coverage.
  Small, but real, and visible only because the truth is known.
- **M1's censoring bias on the elasticities is moderate (14%)**, much smaller than on the event
  lifts (−44%) or the low-stock term. The direction depends on *when* sell-outs happen relative
  to discounts; promotions that cause sell-outs bias toward zero, clearance (full shelves) the
  other way. An early version of the simulator with frequent clearance made M1's elasticity
  bias almost vanish; clearance was made rarer (once a year) because that is more realistic for
  electronics, not to make a test pass, and this sensitivity is part of the story.
- **Coverage is near the lower edge for some cells**: M2 under censoring 92.3% overall, 88% for
  fridges. With about 9 products per category, cluster-robust variances are themselves noisy;
  the t(G−1) critical values help but do not fully fix it.
- **The censored likelihood relies on the distribution's shape**, unlike M1, whose estimating
  equation only needs the mean to be right. Here the true shocks are lognormal-gamma, not pure
  gamma, and the bias stayed at 1%, but a very different real-world demand shape could matter.
- **Competitor prices are assumed exogenous.** In the simulator competitors never react to us.
  If they did, the cross effect κ would need its own instrument.
- **Unseen events and extrapolation**: a model fitted on January-October cannot know Black Friday
  (a test confirms that the training window must contain the events of the forecast window).

---

### 5. What can go wrong (checklist)

| Problem | Symptom | What the code does |
|---|---|---|
| No stock data | cannot tell sold-out days | skips M2, warns; M4 runs uncensored |
| Cost constant within products | no instrument | skips M4 with the reason |
| Weak instrument (F < 10) | M4 unstable, biased toward M2 | warning notice with the F value |
| A flag only on zero-sales days | coefficient → −∞ | dropped before fitting, notice |
| Product never sold with stock left | its demand level is not identified | left out, notice; predicting it raises `InvalidInput` |
| Few products per category | noisy variances | t(G_c − 1) intervals; M3 pools categories |
| Short history | seasonality confounded with trend | no yearly cycle under 365 days |
| Real data violates assumptions | biased "truth" with honest-looking intervals | only the simulator can show this; on real data say which assumptions make an estimate causal |

---

### 6. How to explain this in an interview

- **"What is an elasticity?"** The percentage change in demand for a 1% price change. With a log
  link it is just the coefficient on log price. −2.2 means a 10% discount sells about 26% more.
- **"Why a negative binomial GLM and not OLS?"** Sales are counts with zeros and variance growing
  with the mean. A GLM models the mean directly on the log scale, so coefficients are elasticities
  and percentage lifts, and predictions in units are not biased by retransformation. NB adds one
  parameter for extra spread.
- **"What is censoring?"** When we sell out, sales stop at the stock level, so we only know demand
  was *at least* that. M2 uses P(demand ≥ sales) for those days. In my simulation M1 thought
  Black Friday lifts sales 48%; the truth is 101%, and M2 finds 100%.
- **"What is endogeneity, and why an instrument?"** If prices react to demand we cannot observe,
  price and the error are correlated and every regression is biased; more controls cannot fix
  what nobody measured. Supplier cost moves price but not demand, so I use it in a control
  function: first stage price on cost, then add the residual to the demand model. M1-M3 were 20%
  off; M4 was 0.9% off with 94.5% coverage.
- **"Why a control function and not 2SLS?"** Demand is a nonlinear count model and censored.
  2SLS is linear. The control function works with any likelihood, and I correct the standard
  errors for the estimated first stage with a stacked (Murphy-Topel) sandwich.
- **"Why does 95% coverage matter?"** Bias checks the aim; coverage checks the error bars. A 95%
  interval must contain the truth 95% of the time, or the uncertainty we show a client is a lie.
  That is the same as checking an RTP claim *and* its confidence interval.
- **"How do you know it works?"** I built a market where I know the true elasticities, simulated
  100 markets per scenario and refitted every model: the corrected models land within 1-4% of the
  truth with 92-96% coverage, and the naive ones are 14-80% off, in the direction theory predicts.
  The tests also caught two of my own simulator bugs, which is the point of having a truth.
- **"What is empirical-Bayes shrinkage?"** Pulling each category's estimate toward the average of
  all categories, more for noisier ones, with intervals that admit the average itself was
  estimated. A small bias for less error overall.
- **"What would you check on real data?"** Whether cost really varies within products (instrument
  strength), whether competitor prices react to ours, how stockouts are recorded, and whether the
  training window covers the events you want to predict. Simulation proves the method; it does not
  prove facts about a real market.
