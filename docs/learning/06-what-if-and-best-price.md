## Part 6: the what-if engine and the best-price optimiser

### What was built

Two tools sit on top of the fitted demand model (the "drivers" model of stage 2):

1. **What-if** (`optimize.what_if`): "If I sell product P at price X next week, with competitors
   at Y and my stock at Z, what happens?" It answers with expected demand, expected sales (capped
   by stock), revenue, profit and the chance of selling out, each with a 95% interval, and
   compares all of it with a "no change" baseline.
2. **Best price** (`optimize.best_price`, `optimize.best_price_table`): "Which price earns the
   most profit next week?" It answers with a recommended price, a range for it, a profit curve
   with an uncertainty band, and warnings when the answer is shaky.

Both talk to the model only through the shared `DemandModel` interface (`predict_mean`,
`elasticity`, `draw_params`, `dispersion`), so they work with any model of the M0-M4 ladder.
They were first built against a stand-in model with known parameters, because the real models
were being written at the same time. They were then run end to end on the real simulator and
the real fitted models, and checked against the simulator's true parameters (the section
"Checking against the truth" below has the numbers).

### The what-if computation, step by step

1. **Baseline.** Take the product's most recent observed values before the scenario starts:
   price, list price, cheapest in-stock competitor price, share of competitors out of stock,
   unit cost, and the stock *left over* (see below). Take the calendar's events for the scenario
   days. By default the scenario is the 7 days right after the data ends.
2. **Scenario.** Every input the user sets replaces the baseline value; every input left empty
   keeps it. The answer echoes both, fully filled in, so the UI can initialise its sliders from
   the first call.
3. **Predict each day.** The model gives the expected demand μ_t for each day t.
4. **Add up the days, then apply the stock cap** (next sections).
5. **Money.** revenue = price × expected sales; profit = (price − unit cost) × expected sales.
6. **Uncertainty** with a parametric bootstrap, and **change vs. baseline** with paired draws.

**Which stock?** The data's `stock_on_hand` is the stock at the *start* of a day, before that
day's sales. The scenario starts the day after, so the baseline uses what is left:
max(stock_on_hand − units_sold, 0) of the last day. The first version used the last day's
`stock_on_hand` directly, which counts the last day's sales twice and makes a product that sold
out on its last day look stocked. On the simulated market the next morning's stock equals the
carry-over on 94.6% of days (the rest had a delivery), but equals the previous morning's stock on
only 34.6%. Deliveries that might arrive during the window are unknown, so none are added.

**An entered stock or cost when the data has none.** Comparing a scenario with the baseline only
makes sense if both are measured the same way. Two inputs therefore also fill the *baseline*
when the data lacks them:

- **Unit cost** (`cost_from_request`). Without a cost in the data the baseline has no profit, so
  an entered cost is used for both sides. (Best price does the same and says so with the same
  notice: today's profit also uses the entered cost.)
- **Stock** (`stock_from_request`). The first version capped only the scenario. On data without
  stock (or when no stock was left after the last day, so the baseline assumes a restock), a
  10% price cut with 5 units entered read as "sales −78%": the scenario sold its 5 units, the
  uncapped baseline about 23. That number measured the cap, not the price. Now the entered stock
  caps both sides, and the same request reads "sales about 0%": both sell out. When the data
  *does* have a stock, an entered stock stays a deliberate scenario change ("what if only 2 are
  left?") and the baseline keeps the data's stock. So does an entered stock of 0 ("what if we
  sell out?"): a baseline that sells nothing would leave nothing to compare against.

Events have one subtle rule. `null` means "the calendar's events, each on its own days"; `[]`
means "no events"; a list keeps listed calendar events on their calendar days and switches a
listed event that is not in the calendar on for the whole scenario. That way, sending back the
baseline exactly as it was echoed reproduces the baseline exactly. (A naive "list = active every
day" rule would turn a 2-day holiday into a 7-day one just because the UI round-tripped it.)

### The parametric bootstrap, and why the draws are paired

The model gives point estimates β̂ and their covariance Σ̂ (how uncertain each coefficient is,
and how the uncertainties move together). The parametric bootstrap:

```
draw β(1), ..., β(D) ~ Normal(β̂, Σ̂)            (the model's draw_params)
for each draw d: recompute the outcome f(β(d))   (demand, sales, profit, ...)
95% interval = [2.5% quantile, 97.5% quantile] of f(β(1)), ..., f(β(D))
```

Game-dev analogy: you are not sure of the exact drop rates in your own game's config, so you
re-roll the config from its uncertainty D times, replay the same situation under each config, and
look at the spread of outcomes.

The central value is the plug-in prediction f(β̂), not the mean of the draws. For a log-link
model E[exp(x'β)] > exp(x'β̂) (Jensen's inequality), so the draw mean is biased upwards, and the
plug-in keeps the profit curve's peak exactly at the recommended price.

What the interval means: it is the uncertainty of the **expected** outcome, caused by not knowing
the effects exactly. It is not a prediction interval for next week's actual sales, which would
also include the day-to-day randomness of customers.

**Paired draws.** For "how much does the scenario change things vs. the baseline", each draw d
evaluates *both* the scenario and the baseline:

```
change(d) = 100 · (scenario(d) − baseline(d)) / |baseline(d)|
```

Suppose the product's base demand is uncertain by ±20% but the elasticity is known well. Two
separate intervals would both be ±20% wide, and "scenario minus baseline" built from them would
look hopelessly uncertain. Under one draw, though, the base demand is the same for both, so it
cancels in the ratio, and only the uncertainty that matters (the elasticity) remains. The tests
show the paired interval is more than 3× narrower than combining two separate intervals, and a
no-op scenario gives exactly 0 for every draw.

Game-dev analogy: when you A/B test a balance patch with simulated matches, you replay *the same
seeds* on both builds (common random numbers). Then the difference you see comes from the patch,
not from lucky dice.

The draws are seeded from (dataset, product, model), not from the whole request. So every
scenario of a product uses the same draws: moving a price slider moves the interval smoothly
instead of re-rolling it, and the what-if and best-price pages agree with each other to the last
digit (a test checks this).

### Expected sales when stock runs out

Demand on day t is negative binomial (NB): Y_t ~ NB(mean μ_t, size θ), with
variance μ_t + μ_t²/θ (θ large means close to Poisson). Stock s at the start of the week caps the
week's sales (no delivery inside the window). We need E[min(D, s)] for the weekly total
D = Σ_t Y_t.

**Step 1: one distribution for the week (moment matching).** D has

```
mean     M = Σ μ_t
variance V = Σ (μ_t + μ_t²/θ)
```

We approximate D by the NB with the same mean and variance. Solving V = M + M²/θ_D:

```
θ_D = M² / (V − M) = θ · (Σ μ_t)² / Σ μ_t²
```

This is **exact** when all days have the same mean. In the (r, p) form, NB(r, p) + NB(r', p) =
NB(r + r', p), and equal means give equal p = θ/(θ + μ), so the week is exactly NB(Tμ, Tθ), and
the formula indeed gives θ_D = Tθ. With unequal days it is an approximation. The tests compare it
with the exact distribution (convolution of the daily distributions). Here is the worst relative
error of E[min(D, s)] over stock levels from 0.3× to 1.8× the mean:

| Daily means | θ = 0.5 | θ = 1 | θ = 2 | θ = 4 | θ = 20 |
|---|---|---|---|---|---|
| Equal days | 0 | 0 | 0 | 0 | 0 |
| A normal week: 2, 2, 2, 2, 3, 6, 8 | 1.5% | 0.6% | 0.24% | 0.09% | 0.01% |
| Extreme: six days of 1, one day of 10 | 6.9% | 3.0% | 1.2% | 0.4% | 0.03% |

The simulator's default θ is 4, so realistic errors are well under 1%, much smaller than the
parameter uncertainty. (Simulating every day separately would have no approximation error, but it
adds Monte Carlo noise and costs a lot inside the optimiser's grid. The tests also run that
per-day simulation once and agree with the formula.)

**Step 2: E[min(D, s)] in closed form.** For an integer D and real s ≥ 0, with k = ⌊s⌋:

```
min(D, s) = D · 1{D ≤ k} + s · 1{D > k}
E[min(D, s)] = E[D · 1{D ≤ k}] + s · P(D > k)
```

The first term looks like a sum over k terms, but the NB has a neat identity:

```
j · P(D = j) = M · P(D⁺ = j − 1),   where D⁺ ~ NB(r + 1, p) (same p)
⇒ E[D · 1{D ≤ k}] = M · F⁺(k − 1)
```

(For Poisson the identity is j·P(D = j) = M·P(D = j − 1).) So:

```
E[min(D, s)] = M · F⁺(k − 1) + s · (1 − F(k))
P(stockout)  = P(D > s) = 1 − F(k)
```

That is two CDF evaluations whatever the stock (the CDFs are regularised incomplete beta or gamma
functions). It matters because the optimiser evaluates this for hundreds of prices times hundreds
of parameter draws. The tests check it against brute-force sums to 1e-9.

Game-dev analogy: a limited loot pool. However many players come, you can't hand out more items
than the pool holds, and E[min(demand, pool)] is how many you actually hand out on average.

### Best price: the calculus

Profit as a function of price p, with unit cost c:

```
π(p) = (p − c) · E[sales(p)]
```

**Closed form for constant elasticity, no stock cap.** If E[sales(p)] = A·p^ε (A collects
everything that is not price: base demand, events, competitors):

```
π(p)   = (p − c) · A p^ε
π'(p)  = A p^ε + (p − c) · A ε p^(ε−1)
       = A p^(ε−1) · [ p(1 + ε) − cε ]
π'(p*) = 0  ⇒  p* = c · ε / (1 + ε)
```

Second-order condition:

```
π''(p)  = A ε p^(ε−2) · [ p(1 + ε) − c(ε − 1) ]
π''(p*) = A ε c p*^(ε−2)      (using p*(1 + ε) = cε)
```

A > 0, c > 0, p* > 0 and ε < 0, so π''(p*) < 0: it is a maximum.

**Why ε < −1 is needed.** p* = c·ε/(1+ε) is positive and above cost only when 1 + ε < 0. If
−1 ≤ ε < 0 (inelastic demand), the bracket p(1 + ε) − cε is positive for every price, so profit
*always* rises with price: raising the price loses proportionally fewer sales than it gains per
sale. There is no interior optimum, and the model would say "raise the price forever". The
optimiser then stops at the upper guardrail and warns `no_interior_optimum`. In practice it
usually means the elasticity estimate is wrong (e.g. the naive model M0) or demand is genuinely
inelastic over a short horizon.

**A useful rewrite (the Lerner rule).** From p*(1 + ε) = cε:

```
(p* − c) / p* = −1 / ε
```

The optimal margin as a share of the price is one over the elasticity. With ε = −2 the optimal
margin is 50% (p* = 2c); with ε = −4 it is 25% (p* = 4c/3).

**Sensitivity.** dp*/dε = c / (1 + ε)². Near ε = −1 this blows up: at ε = −1.2 a ±0.1 error in ε
moves p* by about ±2.5c. That is why the recommended range is enormous for barely elastic
products: in a test case with ε = −1.2 (standard error 0.1) and cost 47, p* = 285, and the 95%
range of the optimum fills the whole allowed interval, 171 to 514. The range is honest about it.

### Why the price can be far off while the profit is nearly the same

On the simulated market the best price for air conditioners was 17% below the true optimum.
That sounds bad. But the profit it gives up is only 1.6%. The reason is the shape of the profit
curve near its peak.

**The top of a hill is flat.** At the peak the slope is zero: π'(p*) = 0. A Taylor expansion
around the peak:

```
π(p* + Δp) = π(p*) + π'(p*)·Δp + ½·π''(p*)·Δp² + ...
           = π(p*)            + ½·π''(p*)·Δp² + ...      (π'(p*) = 0)

profit given up ≈ ½ · |π''(p*)| · Δp²
```

The first-order term is gone, so the loss grows with the *square* of the price error. Half the
error, a quarter of the loss. Game-dev analogy: stand on the top of a rounded hill and take a
step. Your height barely changes, because the ground is level at the top. A few more steps and
you start to drop, faster and faster.

**For constant elasticity** we can make this concrete. From the second-order condition above,
π''(p*) = A ε c p*^(ε−2), and π(p*) = (p* − c) A p*^ε with p* − c = −c/(1 + ε). Dividing:

```
|π''(p*)| / π(p*) = ε(1 + ε) / p*²

profit given up / π(p*) ≈ ½ · ε(1 + ε) · δ²,      δ = Δp / p*  (the relative price error)
```

Call κ = ε(1 + ε) the *curvature*. It is 6 at ε = −3, 2 at ε = −2, 0.75 at ε = −1.5, and it
goes to 0 as ε → −1: the closer demand is to unit-elastic, the flatter the top.

Examples: at ε = −2 a 10% price error costs about ½ · 2 · 0.1² = 1% of the profit (exactly
1.2% for a price 10% too low, 0.8% for 10% too high). At ε = −1.5 the same error costs about
0.4%.

**The same flatness makes the peak easy to move.** Write profit on a log-price scale,
x = log p. An error Δε in the elasticity adds Δε · x to the estimated log profit: it tilts the
curve slightly. On a steep peak a small tilt barely moves the top; on a flat peak it moves it a
lot. With curvature κ (in log-price units it is exactly ε(1 + ε)):

```
price error         δ ≈ Δε / κ             (the tilt divided by the curvature)
profit given up       ≈ ½ · κ · δ² = ½ · Δε² / κ
```

Both grow as κ → 0, but the profit loss is multiplied by Δε², which is small (0.01 for an error
of 0.1). For an elasticity error of 0.1:

| ε | κ = ε(1+ε) | price moves by | profit given up | prices within 1% of the best |
|---|---|---|---|---|
| −3 | 6 | 1.7% | 0.08% | ±5.8% |
| −2 | 2 | 5% | 0.25% | ±10% |
| −1.75 | 1.31 | 7.6% | 0.38% | ±12% |
| −1.5 | 0.75 | 13% | 0.67% | ±16% |
| −1.2 | 0.24 | 42% | 2.1% | ±29% |

(These are second-order approximations; they get rough when the price error is large. The last
column is ±√(0.02/κ): solve ½ κ δ² = 1%.)

**What the app shows.** Every best-price answer has a `near_optimal_range`: the prices whose
expected profit is within 1% of the best, read off the model's own profit curve. Two notices
turn the maths above into words:

- `flat_profit` (info) when that range spans at least 20% of the best price, roughly ±10%:
  "Profit is almost flat here: any price from ₾X to ₾Y earns within 1% of the best, so the exact
  price matters little." 20% is where a 10% price error costs under 1% of profit; for constant
  elasticity that is κ ≤ 2, i.e. ε between −2 and −1.
- `near_unit_elastic` (warning) when the elasticity is between −1.75 and −1: "the textbook best
  price is very sensitive to estimation error: an error of 0.1 in it moves that price by about
  N%". At −1.75 that rate is 7.6% per 0.1; with a typical standard error of 0.1 the 95% range
  of the optimum is then about ±15% wide, and it grows without bound towards −1. On the
  simulated market the two categories inside this band were exactly the two with the largest
  price errors. The category table marks such rows with the same code.

So the honest message for a near-unit-elastic product is: "don't trust the exact price, but
don't panic either: any price in the near-optimal range earns almost the same".

### The numerical search

The real model is not purely constant-elasticity. There are events, competitors, and above all
the stock cap, which bends the curve: if stock is short, lowering the price only creates demand
you can't serve. So the optimiser searches numerically:

1. **Grid.** 81 prices across the guardrail interval. One vectorised model call evaluates profit
   for the point estimates and for every bootstrap draw (a 300 × 82 matrix of profits).
2. **Refine the point estimate.** A bounded Brent search (`scipy.optimize.minimize_scalar`)
   between the two grid neighbours of the best grid point. The grid point stays a candidate, so a
   maximum at a guardrail is returned exactly at the bound.
3. **Per-draw optima.** For each draw, take its best grid point and fit a parabola through it and
   its two neighbours:
   `x* = x₁ + h · (y₀ − y₂) / (2(y₀ − 2y₁ + y₂))`. The 2.5% and 97.5% quantiles of the per-draw
   optima form the **recommended range**.
4. **Profit curve band.** For each grid price, the 2.5% and 97.5% quantiles of profit across
   draws.

Game-dev analogy: broad phase, then narrow phase. A coarse sweep finds the right neighbourhood
cheaply, then a precise local method pins it down.

**The required check.** With a constant-elasticity model and no stock cap, the numerical optimum
must equal c·ε/(1+ε). The test covers 15 cases (ε = −1.2, −1.5, −2, −3.5, −6, each with three
costs placing p* *between* grid points, inside the guardrails). The worst relative error is
**2.1e-8**, while the grid step is about 1% of the price, so the refinement, not the grid, does
the work.

**The category table** runs the same maths for every product at once: one draw matrix shared by
all products, products in chunks of 25 per model call, a 41-point grid, and parabolas instead of
a per-product Brent loop. A second parabola on a 10× finer stencil polishes the point estimate.
Measured: the table agrees with the single-product optimiser to within 2.9e-5 of the price, and
200 products with 100 draws take about 3 seconds with the real M4 model (1 to 2 seconds with the
stand-in).

### Unit costs: one number per product, and an assumed cost share

Profit needs a unit cost. Each day's cost is `own_sales.cost`, or the products table's
`unit_cost` on a day without one, and a product's unit cost is the cost on its **latest** day
that has one (before the scenario starts). Not the average: on the simulated market the cost
drifts every day, and the price decision is about the cost you pay now. The Overview page uses
the same rule, so a product shows one cost on every page. (With a start date inside the data,
the scenario uses the cost known on that date.)

The real sample has no costs at all, and its prices are shares of a list price of 1. So the
category table can take a `default_cost_share` s: a product without a cost in the data is given
c = s × its list price, its row says `cost_assumed`, and a table note counts those rows. With
s = 0.6 the real sample's 300 products all get a recommendation (before, none could). The single
best-price page instead asks for a cost by hand.

### Guardrails

```
lower bound = max( c · (1 + min_margin),  p₀ · (1 − max_change) )
upper bound = p₀ · (1 + max_change)
```

- Never below cost (plus an optional margin): a model can recommend selling at a loss when it
  extrapolates badly.
- Never more than ±X% from today's price (20% by default): models are fitted on the prices that
  actually happened, and big jumps also annoy customers.
- If the cost floor is above the upper bound (a product sold far below cost), there is no
  allowed price. The single-product page says so (`InvalidInput`), and the table marks the row
  `no_feasible_price`.
- A recommendation at a bound gets an `at_guardrail` warning that names the binding rule. It
  means "the model would go further; you capped it".

### Extrapolation risk

The model learned from the prices the product was actually sold at. Outside that range it is
extrapolating its functional form: a constant elasticity may hold at −10% but not at +30%. So:

- the observed price range is part of every answer;
- a recommendation or scenario price outside it gets an `extrapolation` warning;
- a price inside the range but with fewer than 5 observed days within ±5% gets
  `thin_price_support`;
- if parts of the curve lie outside the range, the best-price page says so (`curve_extrapolation`).

The bootstrap does **not** cover this risk. Its intervals assume the model's form is right and
only its numbers are uncertain.

### What can go wrong (honest limits)

- **The elasticity must be causal.** The optimiser trusts ε. A naive model (M0) that confuses
  holiday demand with discount effects gives a badly wrong best price. That is why the primary
  model is the most complete one (stockout-corrected, instrumented when possible).
- **Competitors are held fixed.** If we cut prices, a "follower" competitor may follow. That
  reaction isn't in the demand model, so the optimiser assumes it doesn't happen.
- **No cannibalisation.** Each product is optimised on its own; a cheaper TV may steal sales
  from another TV.
- **Correlated days.** The model treats days as independent given its parameters. Real demand
  shocks persist (the simulator uses AR(1) shocks), so real weekly totals vary more, and the
  stockout probability is somewhat understated.
- **Stock in the window.** Stock is taken at the start and never replenished inside the window,
  and every day of the scenario table carries the starting stock (models with a low-stock feature
  see the starting level).
- **No stock left** (the product sold out on its last day) is treated as "unknown, no cap" with
  a warning. Otherwise every baseline would sell nothing. On the default simulated market this
  happens for 35 of 200 products, because the data ends just after the busy pre-New-Year days.
- **Events the model does not know.** A fitted model drops an event it saw too rarely (and M0
  has no events at all). Choosing such an event in a what-if changes nothing, so the answer says
  so (`event_not_in_model`) instead of silently ignoring it.
- **Level intervals are too narrow with the current models** (see "Checking against the truth").
  Changes vs. the baseline and the best-price range are not affected.
- **A current price equal to cost** has zero profit, so a percentage change is undefined. The
  best price then gives the gain as an amount only (`profit_gain`), with `profit_change_pct`
  null and a `zero_current_profit` note; a table row gets the same code. (The first version
  refused to answer.)

### Checking against the truth (the default simulated market)

The simulator knows the true parameters, so the tools can be checked like a casino game's RTP:
compare what they say with what is true. The default market has 200 products over 730 days.
Fitting M2 and M4 takes about 4 seconds; a what-if call takes about 0.2 s and a best-price call
about 0.35 s. The tests in `tests/optimize/test_opt_vs_truth.py` (run with `-m slow`) repeat
every check below.

The simulator's demand has a constant own-price elasticity, so three things are known exactly:

```
true expected demand  = exp(true log-mean without the shock) · E[exp(u)],
                        E[exp(u)] = exp(σ² / (2(1 − φ²)))     (the AR(1) shock's lognormal mean)
true 1%-cut effect    = 0.99^ε − 1
true best price       = c · ε / (1 + ε)                       (no stock cap)
```

**1. Is the baseline sensible?** For every product, the baseline's expected demand for the next
7 days, divided by the true expected demand, per model:

| | Median | 5% to 95% of products | All products together |
|---|---|---|---|
| M4 (primary) | 1.008 | 0.93 to 1.09 | +2.0% |
| M2 | 0.990 | 0.91 to 1.09 | −0.9% |
| M1 | 0.917 | 0.71 to 1.02 | −12.8% |

M1 reads sold-out days as low demand, so it predicts too little. It also learns a false "low
stock lowers demand" effect (about −0.18; the true effect is 0), which hits every baseline whose
leftover stock is low. M2 and M4 correct for both.

**2. Does a 1% price cut do what the true elasticity says?** The stock cap is switched off on
both sides, so the change is pure demand. Per category (true ε in brackets):

| Category | M4 ε̂ (se) | M4 change, 95% interval | True change | M2 change |
|---|---|---|---|---|
| Air conditioners (−1.5) | −1.68 (0.10) | +1.70% [1.51, 1.91] | +1.52% | +1.42% |
| Fridges (−1.6) | −1.70 (0.11) | +1.73% [1.48, 1.94] | +1.62% | +1.45% |
| Washing machines (−1.8) | −1.85 (0.10) | +1.87% [1.69, 2.07] | +1.83% | +1.57% |
| TVs (−2.2) | −2.22 (0.08) | +2.26% [2.11, 2.42] | +2.24% | +1.99% |
| Phones (−2.4) | −2.48 (0.08) | +2.52% [2.36, 2.70] | +2.44% | +2.24% |
| Small kitchen (−2.8) | −2.94 (0.06) | +3.00% [2.90, 3.11] | +2.85% | +2.72% |

The engine's change equals 100·(0.99^ε̂ − 1) to about 1e-14, so it passes the model's elasticity
through exactly. M4's interval contains the true effect in 5 of 6 categories (Small kitchen is
2.4 standard errors off). M2 is too small in every category and misses the truth in 4 of 6. The
default market has some price endogeneity: the shop raises prices when demand is strong, which
makes demand look less price-sensitive than it is. Only M4's instrument removes that.

**3. Does best price find the true optimum?** For one product per category, the cost is set so
that the true optimum c·ε/(1+ε) is exactly today's price. The stock cap is off and the
guardrails allow ±90%. Recommended price vs. the true optimum:

| Category | M4 | M2 |
|---|---|---|
| TVs | −0.9% | +11.2% |
| Phones | −2.3% | +7.0% |
| Small kitchen | −2.6% | +2.7% |
| Washing machines | −3.1% | +24.7% |
| Fridges | −9.2% | +24.9% |
| Air conditioners | −17.4% | +15.4% |

The recommendation matches the closed form for the model's own ε̂ to 4e-8. M4's recommended range
covers the true optimum in 5 of 6 categories; M2's covers it in 2 of 6. The two categories with
the biggest errors have ε near −1. That is the sensitivity d log p*/dε = 1/(ε(1+ε)) in action: at
ε = −1.5 an error of 0.18 in ε moves the best price by 17%. M2's elasticities are biased
towards zero, so it overprices: a less price-sensitive customer "allows" a higher margin.

**4. The category table** for all 200 products takes about 3 seconds with M4 and 100 draws. 174
of 200 recommendations sit at the +20% guardrail. That is correct, not a bug: the simulated shop
sells at about 1.25 to 1.67 times its cost, while the true elasticities make the profit-maximising
markup ε/(1+ε) = 1.56 (Small kitchen) to 3.0 (Air conditioners) times the cost. The shop
underprices, and the guardrail stops the jump.

**5. The intervals of levels were too narrow (found here, now fixed).** The 95% interval of
the baseline's expected demand first contained the true value for only 63% of products with M4
(59% with M2), instead of about 95%. The cause was in the fitted models' covariance, not in the
bootstrap. The models cluster their standard errors by product, and each product's own intercept
α_i is informed by that product alone. At the estimate, the sum of α_i's score over its own
product is exactly zero (that is the equation that defines α̂_i). So the cluster-robust "meat"
got nothing from α_i's own noise, and only the part that flows in from the shared coefficients
was left: the covariance gave the intercepts a standard deviation of about 0.012, while their
actual sampling standard deviation is about 0.039. The fix (in `models/forward/engine.py`,
`own_effect_variance`) adds each product's own variance back: a time-series (Newey-West, HAC)
variance of the product's score, divided by its information squared. With it the coverage on
that market was **90%**. A later study (Part 1, "Error bars on demand levels") found the rest:
the HAC estimate was itself a little too small and noisy, fixed with a fixed-b correction, and
the default market is simply an unlucky one, because all its products share the same coefficient
errors. Coverage is now 92% on the default market and 94.4% averaged over 20 markets. (An earlier
guess blamed the NB dispersion θ being held fixed in the draws; measured, its effect is about a
millionth of the variance, so it was wrong.) The test `test_baseline_demand_intervals_cover_the_truth`
now checks a coverage between 90% and 98%.

Two kinds of results are unaffected. A change vs. the baseline is a ratio under the same draw,
where α_i cancels (exactly without a stock cap, nearly with one). And with a constant elasticity
and no stock cap, the best price does not depend on α_i at all.

**6. What does a wrong best price cost in money?** Item 3 measured the price error. Here the
true profit at the recommended price is compared with the true profit at the true optimum, both
from the simulator's true demand in the same week (same setting as item 3: cost chosen so the
true optimum is today's price, guardrails ±90%, no stock cap):

```
profit given up = 1 − π_true(recommended) / π_true(true optimum)
```

| Category | true ε | M4 ε̂ | price vs. truth | profit given up | truth in the 1% range? |
|---|---|---|---|---|---|
| Air conditioners | −1.5 | −1.68 | −17.4% | 1.56% | no (range 0.73 to 0.95 of it) |
| Fridges | −1.6 | −1.70 | −9.2% | 0.48% | yes |
| Washing machines | −1.8 | −1.85 | −3.1% | 0.08% | yes |
| TVs | −2.2 | −2.22 | −0.9% | 0.01% | yes |
| Phones | −2.4 | −2.48 | −2.3% | 0.09% | yes |
| Small kitchen | −2.8 | −2.94 | −2.6% | 0.19% | yes |

A 17% price error costs 1.6% of the profit, a 9% error 0.5%. The second-order formula
½ · ε(1 + ε) · δ² (with δ = log of the price ratio) is within 12% of these exact losses. The
true optimum lies inside the near-optimal range in 5 of 6 categories; the miss (air
conditioners) still loses only 1.6%. The biased M2 overprices by 3% to 25% and gives up 0.2% to
2.9% (mean 1.3%, against 0.4% for M4).

In the realistic setting (every product with its own cost, the default ±20% guardrails) the
loss is smaller still: 0.03% on average and at most 0.19% over 200 products with M4. Most
recommendations and true optima sit at the same +20% guardrail, because the simulated shop
underprices. The tests in `tests/optimize/test_opt_profit_vs_truth.py` repeat all of this.

### Choices and why

| Choice | Why |
|---|---|
| Moment-matched NB for the week | Exact for equal days, under 1% error for realistic weeks, closed-form and fast |
| Closed form for E[min(D, s)] | Two CDF calls per evaluation, no simulation noise, vectorises over draws × prices |
| Plug-in central value, bootstrap quantiles for intervals | Avoids Jensen bias; curve peak = recommendation |
| Paired draws for changes | The shared uncertainty cancels; no-op = exactly 0 |
| Seed per (dataset, product, model) | Smooth sliders, consistent pages, reproducible |
| Grid + Brent (single), grid + parabolas (table) | Robust global search, then precision; the table stays interactive |
| Explicitly requested but unfitted model → `InvalidInput` | The request is wrong; a missing *primary* model → `AnalysisNotReady` (re-run Drivers) |
| An entered stock or cost also fills a baseline that lacks it | Otherwise the change measures the missing input, not the scenario |
| `flat_profit` at a 1% range ≥ 20% of the price | A 10% price error then costs under 1% of profit (ε between −2 and −1) |
| `near_unit_elastic` for −1.75 < ε < −1 | An error of 0.1 in ε moves the price ≥ 7.6%; flagged the two worst categories on the simulator |
| Every message through `pricelab.text` | "₾1,450.00" or "0.80 of the list price", "8 Oct 2025", "1 week"/"2 weeks", never a bare number |

### How to explain this in an interview

- **"How does the what-if work?"** It takes the latest observed situation of the product as the
  baseline, changes only what you ask, predicts daily demand with the fitted model, adds the days
  into one negative-binomial total, caps it by stock with an exact formula for E[min(D, s)], and
  turns that into revenue and profit.
- **"Where do the intervals come from?"** A parametric bootstrap: draw the model's coefficients
  from their estimated covariance, recompute, take the 2.5% and 97.5% quantiles. They show how
  well the effects are estimated, not next week's random noise.
- **"Why paired draws?"** Comparing scenario and baseline under the same coefficient draw cancels
  the uncertainty they share, like replaying the same random seeds on two builds of a game. A
  no-change scenario gives exactly zero.
- **"What is the optimal price?"** Maximise (p − c)·E[sales]. For constant elasticity the
  first-order condition gives p* = c·ε/(1+ε), a maximum by the second-order condition, and only
  when ε < −1; equivalently, the margin share is −1/ε. With ε = −2 you price at twice the cost.
- **"What if demand is inelastic?"** Then profit rises with price without limit: the model has no
  interior optimum. The tool stops at the guardrail and warns instead of recommending a silly
  price.
- **"How do you know the optimiser is right?"** A test with a constant-elasticity model: the
  numerical optimum matches c·ε/(1+ε) to 2e-8 relative in 15 cases placed between grid points.
  The stock formulas are checked against exact convolutions and a Monte Carlo.
- **"And on realistic data?"** On a simulated market whose true parameters are known, the
  instrumented model's best price lands within 1-3% of the true optimum for the elastic
  categories, and its range covers the truth in 5 of 6 categories. The biased model (M2) misses
  by up to 25%. The same check also found a real problem: the level intervals were too narrow,
  traced to how the models' standard errors treat each product's own intercept.
- **"Your best price was 17% off the truth. Isn't that bad?"** For the price, yes; for the
  money, no: it gave up 1.6% of the profit. Near the peak the profit curve is flat, so the loss
  is second order, ½·π''·Δp², about ½·ε(1+ε)·δ² for constant elasticity. The same flatness
  that makes the price hard to pin down makes it matter little. The app shows the prices within
  1% of the best and says when that range is wide.
- **"What would you not trust?"** Prices outside the observed range (extrapolation is flagged),
  elasticities near −1 (the optimum is extremely sensitive: dp*/dε = c/(1+ε)²; the app warns
  between −1.75 and −1), and anything that ignores competitor reactions.
