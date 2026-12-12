# PriceLab: statistical methods

This document describes the statistics behind every screen of PriceLab: the market simulator
that provides a known truth, the demand models M0-M4, how their standard errors are computed,
the Monte Carlo study that checks them, the what-if engine, the best-price optimiser, the
accuracy backtest, the competitor-discount model and the data-import rules. Each section says
what the method assumes and where it fails.

Two kinds of data appear below, and they are never mixed up:

- **Simulated** data comes from PriceLab's own market simulator. Its true parameters are known,
  so it can test whether a method recovers them. It proves the *method*, not facts about any
  real market.
- **Real** data is the bundled sample of FreshRetailNet-50K: fresh-grocery sales from China
  (CC BY 4.0, see [`data/sample/README.md`](../data/sample/README.md)). It shows that the methods
  run on real data. It is not electronics data and has no competitor prices or unit costs.

Code paths are given as `backend/pricelab/...`. The plain-language companion to this document is
[`LEARNING.md`](LEARNING.md).

## Contents

1. [Notation](#1-notation)
2. [The market simulator](#2-the-market-simulator)
3. [Features](#3-features)
4. [Demand models M0-M4](#4-demand-models-m0-m4)
5. [Standard errors and intervals](#5-standard-errors-and-intervals)
6. [What each model assumes](#6-what-each-model-assumes)
7. [Monte Carlo validation](#7-monte-carlo-validation)
8. [The what-if engine](#8-the-what-if-engine)
9. [Best price](#9-best-price)
10. [Accuracy backtest](#10-accuracy-backtest)
11. [The reverse model: competitor discounts](#11-the-reverse-model-competitor-discounts)
12. [Data import rules](#12-data-import-rules)
13. [Limitations](#13-limitations)
14. [References](#14-references)

## 1. Notation

| Symbol | Meaning |
|---|---|
| $i$, $c(i)$, $t$ | product, its category, day |
| $y_{it}$ | units sold |
| $D_{it}$ | demand (what customers wanted to buy); $y_{it} = \min(D_{it}, s_{it})$ |
| $s_{it}$ | stock at the start of the day (`stock_on_hand`) |
| $p_{it}$, $\bar p_i$ | our selling price; the product's typical price (median list price over the training history) |
| $q_{it}$ | the cheapest *in-stock* competitor price |
| $\mu_{it}$ | expected demand, $E[D_{it}]$ |
| $\theta$ | negative-binomial size: $\operatorname{Var}(D) = \mu + \mu^2/\theta$ |
| $\varepsilon_c$, $\kappa_c$ | own-price elasticity and competitor-price (cross) effect of category $c$ |
| $h_e$ | log-scale lift of event $e$; the reported lift is $100(e^{h_e}-1)$ % |
| $\rho$ | effect of the share of competitors out of stock |
| $u_{it}$ | unobserved demand shock |
| $G$ | number of clusters (products) |

All demand models use a log link, so a coefficient on $\log p$ is an elasticity: with
$\varepsilon = -2.2$, a 10% price cut changes expected demand by $0.9^{-2.2} - 1 \approx 0.26$, that is +26%.

## 2. The market simulator

Code: `backend/pricelab/sim/`. One 200-product, 730-day market takes well under a second.
The same configuration and seed always give identical tables.

### 2.1 Demand

For product $i$ in category $c$ on day $t$:

$$
\log \lambda_{it} = \alpha_i + s_{\text{dow}(t)} + s_c(t) + \sum_e h_e E_e(t)
+ \varepsilon_c \log\frac{p_{it}}{\bar p_i} + \kappa_c \log\frac{q_{it}}{\bar p_i}
+ \rho \cdot \text{oos}_{it} + u_{it}
$$

$$
u_{it} = \phi\, u_{i,t-1} + \eta_{it}, \qquad \eta_{it} \sim N(0, \sigma^2)
$$

$$
D_{it} \sim \text{NB}(\text{mean } \lambda_{it}, \text{size } \theta), \qquad y_{it} = \min(D_{it}, s_{it})
$$

- $\alpha_i$: log base demand $= \log 6 - 0.8 \log(\bar p_i / 100) + \text{noise}$ (sd 0.35), so
  cheap items sell more.
- $s_{\text{dow}}$: day-of-week effects $(-0.06, -0.08, -0.05, -0.02, 0.04, 0.12, 0.05)$ for
  Monday to Sunday.
- $s_c(t) = A_c \cos(2\pi (t - t_c)/365.25)$: a yearly cycle per category, with $A_c$ drawn
  from $[0.05, 0.20]$; air conditioners get $A_c = 0.40$ with a peak in mid-July.
- $E_e(t)$: the event exposure with build-up (section 3.2). True lifts include Black Friday
  $h = 0.70$, the pre-New-Year window $0.45$, back to school $0.15$, Valentine's Day $0.12$,
  New Year's Day $-0.20$ and Easter $-0.10$.
- The negative binomial is drawn as a gamma-Poisson mixture:
  $G \sim \text{Gamma}(\theta, 1/\theta)$, $D \sim \text{Poisson}(\lambda G)$.
- $u_{it}$ is never recorded. It is what makes price endogenous when the shop reacts to it.

Default true values:

| Category | $\varepsilon_c$ | $\kappa_c$ |
|---|---|---|
| TVs | −2.2 | 0.9 |
| Fridges | −1.6 | 0.6 |
| Washing machines | −1.8 | 0.7 |
| Air conditioners | −1.5 | 0.5 |
| Small kitchen | −2.8 | 1.1 |
| Phones | −2.4 | 1.0 |

and $\rho = 0.4$, $\theta = 4$, $\phi = 0.6$, $\sigma = 0.15$; 200 products, 730 days from
2024-01-01, 4 competitors, seed 42. The true effect of the low-own-stock flag is 0: low stock
hides demand, it does not change it.

### 2.2 Stock and censoring

Our shop runs an $(s, S)$ policy: each evening, if stock on hand plus stock on order is at or
below the reorder point, it orders up to $S$; the order arrives after 3 to 9 days. The four
`stockout_level` settings were calibrated by simulation (8 markets each) to 0%, 2.8%, 7.8% and
21.8% of product-days sold out (none, low, medium, high).

On a sold-out day we observe $y = s$, but demand could have been anything at or above $s$.
That is right-censoring.

### 2.3 How prices are set (what makes naive methods fail)

Our regular price is $R_{it} = \bar p_i \exp(\tau k_{it} + \gamma u_{it})$ and the selling price
is $R_{it}(1 - d_{it})$, where $d_{it}$ is the discount depth.

1. **Seasonal discounts.** In Black Friday week 75% of products are discounted 10-30%, in the
   pre-New-Year window 65% are discounted 8-25%: discounts coincide with high demand. Leaving
   events out of a model gives the discount the holiday's credit (omitted-variable bias).
2. **Reaction to demand shocks.** $\gamma = 0.1 \times$ `price_endogeneity` (default 0.5). The
   shop prices up into strong demand and down into weak demand, so $\log p$ is correlated with
   $u$ (endogeneity). At `price_endogeneity = 0` the measured $\lvert\text{corr}(\log p, u)\rvert$
   is below 0.02.
3. **Cost pass-through.** $\tau = 0.8$. The supplier-cost shock $k_{it}$ jumps to a new
   $N(0, 0.06^2)$ level with probability 1/60 per day. It moves our price but never enters
   demand: a valid instrument by construction.
4. **Clearance.** About once a year per product, a random oversized delivery triggers a 10-25%
   discount for 10-21 days. The trigger is random, so it does not leak $u$ into the price.
5. **Short promotions.** About one every 40 days per product, 10-25% off for 3-7 days.
6. **Competitors.** Each has a price index, its own promotions and repricing, and
   out-of-stock spells (a Markov chain with mean spell length 4 days). *Leaders* start event
   discounts 4-10 days before an event; *followers* copy the leaders' discounts 2-5 days later,
   matching 70-100% of the depth. Competitors never react to our price, so $q_{it}$ is
   exogenous in our demand equation.

Every discount trigger is independent of $u$. Otherwise `price_endogeneity = 0` would not
really switch endogeneity off.

### 2.4 The truth file

Each simulated dataset carries `truth`: every $\varepsilon_c$, $\kappa_c$, $h_e$, $\rho$,
$\theta$, $\phi$, $\sigma$, the day-of-week effects, the competitor personalities and the
uncensored demand. A test rebuilds the regression columns from the published tables with the
*models'* feature code, subtracts the true effects from $\log \lambda$, and checks that the
remainder is an AR(1) process with $\phi$ within 0.03 of 0.6 and $\sigma$ within 0.01 of 0.15.
That only passes if the simulator and the models define every feature identically.

## 3. Features

Code: `backend/pricelab/features/design.py`. A `FeatureSpec` is learned once from the training
history and reused for every prediction, so a model can predict any scenario (another price,
date, competitor price or stock level) from exactly the columns it was fitted on.

### 3.1 Columns

| Term | Column |
|---|---|
| `elasticity:<c>` | $\log(p/\bar p_i) \cdot 1[c(i) = c]$ |
| `cross:<c>` | $\log(q/\bar p_i) \cdot 1[c(i) = c]$ |
| `competitor_price_missing` | 1 when the row has no competitor price |
| `rho` | share of competitors out of stock |
| `own_low_stock` | 1 when $0 < s \le \max(1, 2\bar y_i)$, with $\bar y_i$ the product's typical daily sales |
| `event:<e>` | event exposure $E_e(t)$ |
| `dow:<day>` | day of week (Monday is the reference), daily data only |
| `season:<c>:<k>` | $\sin(2\pi k t/365.25)$, $\cos(2\pi k t/365.25)$, $k = 1, 2$, per category, with at least 365 days of history |

$\bar p_i$ is the median list price over the training history (the median selling price when
no list price is given). Its exact value does not matter: every model has a product effect
$\alpha_i$, and $\varepsilon \log(p/\bar p) = \varepsilon \log p - \varepsilon \log \bar p$,
where the last term is a per-product constant absorbed by $\alpha_i$. The elasticity is learned
only from price changes *within* a product.

### 3.2 Events with build-up

With build-up length $B$ (7 days for Black Friday, the pre-New-Year window and back to school;
3 for Valentine's Day; 0 for public holidays):

```math
E_e(t) = \begin{cases} 1 & \text{on the event's days} \\ 1 - k/(B+1) & k \text{ days before the next event day}, \ k = 1, \dots, B \\ 0 & \text{otherwise} \end{cases}
```

One coefficient $h_e$ covers the whole profile. An event needs at least 10 rows with non-zero
exposure in the training data to be estimated.

### 3.3 Graceful degradation

Missing inputs switch terms off, each with a notice in the UI: no competitor table drops
`cross`, `rho` and the missing flag; no stock drops `own_low_stock` and the censoring
correction; weekly data drops day of week; less than a year of history drops the yearly cycle.
Terms without variation, terms that are exactly collinear with earlier ones once product
effects are removed (checked with a QR decomposition of the within-product columns), and
indicators that are active only on zero-sales days (whose coefficient would run off to
$-\infty$) are dropped and reported.

## 4. Demand models M0-M4

Code: `backend/pricelab/models/forward/`. The *primary* model, used by What-if and Best price,
is the most complete one that fitted, in the order M4, M2, M1, M3, M0.

### 4.1 M0: the naive model

Ordinary least squares of $\log(1+y)$ on $\log p$, pooled over all products and days:

$$
\log(1 + y_{it}) = a + b \log p_{it} + e_{it}
$$

with heteroskedasticity-robust (HC1) standard errors. It has no product effects (it compares
cheap products that sell a lot with expensive ones that sell little), no events (discounts get
the holiday's credit), no censoring correction and no instrument. It exists to show the trap.
Predictions retransform with Duan's smearing factor, $E[y] = \bar s\, e^{a + b\log p} - 1$,
$\bar s = \text{mean}(e^{\hat e})$.

### 4.2 M1: negative-binomial GLM with product effects

$$
\log \mu_{it} = \alpha_i + x_{it}'\beta, \qquad y_{it} \sim \text{NB2}(\mu_{it}, \theta)
$$

Why not OLS on log sales: sales are counts with many zeros ($\log 0$ is undefined), their
variance grows with the mean, and $\exp(E[\log y]) \neq E[y]$, so predictions in units would
be biased. A GLM models the mean directly. The Poisson forces $\operatorname{Var} = \mu$;
retail counts are more spread out, which NB2 allows through $\theta$.

The per-observation log-likelihood, with $\eta = \log \mu$:

$$
\ell = \ln\Gamma(y+\theta) - \ln\Gamma(\theta) - \ln\Gamma(y+1) + \theta \log\frac{\theta}{\theta+\mu} + y \log\frac{\mu}{\theta+\mu}
$$

$$
\frac{\partial \ell}{\partial \eta} = \frac{\theta (y - \mu)}{\theta + \mu}, \qquad
\frac{\partial^2 \ell}{\partial \eta^2} = -\frac{\theta \mu (y + \theta)}{(\theta + \mu)^2}
$$

$\theta$ is estimated jointly as $a = \log\theta$, bounded to $[-6, 12]$.

**Fitting.** Newton's method with a backtracking line search. Each row touches exactly one
$\alpha_i$, so the negative Hessian $N$ has an arrowhead shape: a diagonal block $D$ for the
product effects, a border $B$ and a small dense block $C$ for $\gamma = (\beta, a)$. The Newton
system is solved through the Schur complement

$$
S = C - B' D^{-1} B, \qquad \delta_\gamma = S^{-1}(g_\gamma - B' D^{-1} g_\alpha), \qquad
\delta_\alpha = D^{-1}(g_\alpha - B \delta_\gamma)
$$

at cost $O(Gm^2 + m^3)$ instead of $O((G+m)^3)$. If $N$ is not positive definite (censored
terms are not log-concave everywhere), a ridge is added (Levenberg damping). The full ladder
M0-M4 fits in about 6 seconds on 200 products × 730 days (146,000 rows), with 3-5 Newton
iterations per likelihood.

M1 has every control but still reads sales as demand.

### 4.3 M2: the censored likelihood

On a sold-out day ($y = s$), the observation says only "demand was at least $y$". Its
likelihood term is the tail probability. With $x = \mu/(\theta + \mu)$ and the regularised
incomplete beta function $I$:

$$
\ell = \log P(Y \ge y) = \log I_x(y, \theta)
$$

Its derivative has a closed form:

$$
\frac{\partial \ell}{\partial \eta} = \frac{y\, P(Y = y)}{P(Y \ge y)}, \qquad
\frac{\partial^2 \ell}{\partial \eta^2} = s_\eta \frac{\theta (y - \mu)}{\theta + \mu} - s_\eta^2,
\quad s_\eta = \frac{\partial \ell}{\partial \eta}
$$

In the Poisson limit this is the familiar $\frac{d}{d\mu} P(Y \ge y) = P(Y = y - 1)$. A day
censored at $y = 0$ gives $P(Y \ge 0) = 1$ and carries no information. The derivatives in
$\theta$ have no closed form and use central finite differences of these exact expressions.
Far in the upper tail, where $I$ underflows, the geometric bound
$P(Y \ge y) \approx P(Y = y)/(1 - r)$ with $r = x(y + \theta)/(y + 1)$ keeps it finite.

A day counts as censored when its `stockout` flag is set (if the data has that column), or
otherwise when units sold reach the opening stock.
Products that never sold on a day with stock left are dropped: their $\alpha_i$ is not
identified.

### 4.4 M3: empirical-Bayes shrinkage

M3 takes M2's per-category elasticities $y_c$ with sampling variances $s_c^2$ (M1's without
stock data) and pulls them toward a common mean. Model:
$y_c \mid \varepsilon_c \sim N(\varepsilon_c, s_c^2)$, $\varepsilon_c \sim N(\mu, \tau^2)$.

1. Between-category variance by DerSimonian-Laird, with $w_c = 1/s_c^2$,
   $\bar y_w = \sum w_c y_c / \sum w_c$ and $Q = \sum w_c (y_c - \bar y_w)^2$:

$$
\hat\tau^2 = \max\left(0, \frac{Q - (C - 1)}{\sum w_c - \sum w_c^2 / \sum w_c}\right)
$$

2. Random-effects mean, with $w_c^{\ast} = 1/(s_c^2 + \hat\tau^2)$:
   $\hat\mu = \sum w_c^{\ast} y_c / \sum w_c^{\ast}$, $\operatorname{Var}(\hat\mu) = 1/\sum w_c^{\ast}$.

3. Posterior mean, with shrinkage factor $B_c = s_c^2/(s_c^2 + \hat\tau^2)$:

$$
\tilde\varepsilon_c = (1 - B_c)\, y_c + B_c\, \hat\mu
$$

4. Posterior variance with Morris' allowance for having estimated $\mu$ and $\tau^2$:

$$
V_c = s_c^2 (1 - B_c) + B_c^2 \operatorname{Var}(\hat\mu) + \frac{2 B_c^2 (y_c - \hat\mu)^2}{\max(C - 3, 1)}
$$

The last two terms keep the interval from pretending that $\mu$ and $\tau^2$ were known. The
full parameter covariance is propagated as $J \Sigma J'$, with $J$ the linear map of step 3,
and each shrunk variance is then raised to $V_c$. Shrinkage trades a small bias for extreme
categories for less error on average: on the 60-product Monte Carlo markets (about 10 products
per category) the pull is 5-50%; on the default 200-product market it is 1-3%.

### 4.5 M4: control function with a cost instrument

An instrument moves the price but has no other route to demand. Supplier cost is the classic
one. The assumption, stated plainly: cost shocks are unrelated to demand shocks. In the
simulator that is true by construction; on real data it must be argued.

Two-stage least squares is linear. Demand here is a count model and censored, so M4 uses a
control function (Rivers-Vuong; Petrin-Train):

1. **First stage.** OLS with product effects (within transformation):

$$
\log p_{it} = \pi_z \log c_{it} + w_{it}'\pi_w + a_i + v_{it}
$$

   where $w_{it}$ holds every exogenous regressor of the demand model (everything except the
   own-price terms). The residual $v_{it}$ is the part of today's price that cost and the
   controls do not explain; it contains the shop's reaction to $u_{it}$. Strength is checked
   with a cluster-robust Wald test of $\pi_z$ (an F statistic with one restriction); below 10
   (Staiger-Stock) the app warns of a weak instrument. On the default simulated market
   $F \approx 7{,}100$ and the pass-through is 0.81 (a 10% cost rise moves our price 8.1%).

2. **Second stage.** M2's censored likelihood (M1's without stock) with $v_{it}$ added:
   $\log \mu_{it} = \alpha_i + x_{it}'\beta + \lambda v_{it}$. Given $v$, the remaining price
   variation comes from cost shocks only. $\lambda > 0$ is itself evidence that the shop priced
   up into strong demand.

**Standard errors for a generated regressor (Murphy-Topel, stacked form).** $v$ depends on the
estimated $\pi$; ignoring that makes the intervals too narrow. Both stages are stacked as one
system of estimating equations $\sum_g [g_{1g}(\pi); g_{2g}(\vartheta, \pi)] = 0$, whose
Jacobian is block-triangular: $A_{11}$ for the first stage, $A_{21}$ and $A_{22}$ for the second,
and zero in the corner (the first stage does not depend on the second). The second-stage
covariance uses corrected cluster scores

$$
\tilde s_g = g_{2g} - A_{21} A_{11}^{-1} g_{1g}, \qquad
V = A_{22}^{-1} \Big( \sum_g \tilde s_g \tilde s_g' \Big) A_{22}^{-1} \cdot \frac{G}{G-1}
$$

with $A_{11} = -\tilde W'\tilde W$ ($\tilde W$ the within-transformed first-stage regressors),
$g_{1g} = \sum_{t \in g} \tilde W_t v_t$, and
$A_{21} = -\lambda \sum_t \frac{\partial^2 \ell_t}{\partial \eta^2} \tilde x_t \tilde W_t' - e_\lambda \sum_t \frac{\partial \ell_t}{\partial \eta} \tilde W_t'$.
This is exact to first order and costs milliseconds, where a bootstrap would need hundreds of
refits inside every Monte Carlo market.

**Prediction: the average structural function.** In a what-if the shop *sets* the price, so
the right demand averages over the shocks:

$$
\mu(p, x) = \exp(\alpha_i + x'\beta) \cdot \frac{1}{K} \sum_{k=1}^{K} e^{\lambda v_k}
$$

over $K = 4{,}000$ stored first-stage residuals. Plugging in an observed $v$ would answer a
different question (demand on that day, given its shock).

M4 is skipped, with the reason shown, when there is no cost column, when cost is missing on
some rows, or when cost varies within fewer than two products.

## 5. Standard errors and intervals

### 5.1 Cluster-robust sandwich

Days of one product share the persistent shock $u$, so they are not independent. With $U_g$
the sum of the score vector over product $g$'s rows and $N$ the negative Hessian:

$$
V = N^{-1} \Big( \sum_{g=1}^{G} U_g U_g' \Big) N^{-1} \cdot \frac{G}{G - 1}
$$

(CR1). It stays valid under any correlation within a product and under a misspecified
variance, as long as products are independent and the mean model is right. M0 uses HC1 instead.

### 5.2 The own-effect fix

Each product effect $\alpha_i$ is informed by its own product only, so it is its own cluster.
At the estimate its score sum is exactly zero (that equation defines $\hat\alpha_i$), so the
sandwich above sees no sampling noise in $\alpha_i$ at all, only the part passed on from
$\beta$. The fix adds the product's own variance to the $\alpha$ diagonal:

$$
\operatorname{Var}(\hat\alpha_i) \mathrel{+}= f_i\,\frac{\text{HAC}_i}{D_i^2}, \qquad
D_i = \sum_{t \in i} -\frac{\partial^2 \ell_t}{\partial \eta^2}, \qquad
\text{HAC}_i = \gamma_{i,0} + 2 \sum_{l=1}^{L} \Big(1 - \frac{l}{L+1}\Big) \gamma_{i,l}
$$

where $\gamma_{i,l}$ is the lag-$l$ autocovariance of product $i$'s per-row scores
$\partial \ell_t / \partial \eta_t$ in time order (Newey-West with Bartlett weights,
$L = 14$ days, capped at the product's row count minus one), and

$$
f_i = \big(c(b_i)/1.96\big)^2, \qquad c(b) = 1.96 + 2.9694\,b + 0.4160\,b^2 - 0.5324\,b^3, \qquad
b_i = (L+1)/n_i
$$

is the fixed-b correction of Kiefer and Vogelsang (2005) for the Bartlett kernel. The HAC is
computed from residual scores that sum to zero, which biases it down by about $b$, and it is
itself noisy, which fattens the tails of $(\hat\alpha_i - \alpha_i)/\widehat{\text{se}}$. For
730 days $b = 15/730$, $c = 2.021$ and $f = 1.063$; for 100 days $f = 1.52$. (A simulation with
$n = 730$, $L = 14$ gives $c = 2.010$, so the formula is slightly cautious.)

This matters only for predictions of *levels* (demand, sales, revenue, profit). 95% intervals
for the 7-day baseline expected demand (M4, default market) covered the simulator's truth for
63% of products without the own variance, 90.0% with the plain HAC and 92.0% with $f_i$. Over
20 default markets (4,000 product windows) they cover 94.4% (normal intervals from the same
covariance: 95.2%). Per market the coverage ranges from 92% to 97%, because all products of a
market share the same coefficient errors: on the default market (seed 42) the season,
competitor-price, elasticity and event errors happen to push every window the same way, which
costs about 3 points there alone.

What was ruled out, with measurements: holding $\theta$ fixed in the draws (its effect on
$\hat\alpha_i$ is about $10^{-6}$ of the own variance); a longer HAC window (score
autocorrelation is weak, lag-1 0.03, and 30, 60 or 120 lags make the intervals *less* accurate);
and bias (own-part mean $z$ +0.09; stockouts make the level about 0.2% low). Elasticities,
lifts, changes versus a baseline and best-price ranges use the $\beta$ block only and were not
affected, so the Monte Carlo results in section 7 did not change.

### 5.3 t critical values

Intervals are $\hat b \pm t_{0.975, \nu}\, \widehat{\text{se}}$, not $\pm 1.96\,\widehat{\text{se}}$.
For each term, $\nu$ is the number of products with a non-zero value in that column, minus one.
A category's elasticity is informed only by that category's products (about 10 per category on
the Monte Carlo markets), and with few clusters the variance estimate itself is noisy. For
$\log\theta$, $\nu = G - 1$; M3 keeps the base model's $\nu$; M0 uses $n - 2$.

### 5.4 Lifts and percentages

Event, $\rho$ and low-stock coefficients are reported as $100(e^{b} - 1)$ %, with the interval
ends transformed the same way. Because $\exp$ is increasing, the transformed interval keeps
its coverage exactly (the point estimate $e^{\hat b}$ is not unbiased for $e^b$, but the
interval is).

## 6. What each model assumes

None of these models proves causality from observational data by itself. Each estimate is
causal only under its assumptions:

| Model | Assumes | Fails when |
|---|---|---|
| M0 | Price is the only thing that varies | Always, in practice: products, events and stockouts confound it |
| M1 | The controls capture everything that moves both price and demand; sales equal demand | Stockouts (censoring); prices that react to unobserved demand |
| M2 | As M1, plus: the stockout flag marks the censored days; the NB shape of demand is right in the tail | Prices that react to unobserved demand; a very different demand distribution |
| M3 | As its base model, plus: category elasticities come from one normal distribution | Extreme categories are pulled toward the mean (a small, known bias) |
| M4 | As M2, plus: cost moves price (relevance) and cost shocks are unrelated to demand shocks (exclusion) | Cost reacts to demand; cost barely varies (weak instrument) |

Two further assumptions hold for every model: competitor prices are exogenous (in the
simulator competitors never react to us; in a real market they may), and products are
independent (no cannibalisation).

## 7. Monte Carlo validation

Code: `backend/pricelab/montecarlo/`. Results: [`docs/results/montecarlo-default.json`](results/montecarlo-default.json)
and [`docs/results/montecarlo-combined.json`](results/montecarlo-combined.json).

### 7.1 Design

Each scenario changes two simulator settings to fool specific methods:

| Scenario | Settings | Expected unbiased | Expected biased |
|---|---|---|---|
| censoring | `stockout_level` high, `price_endogeneity` 0 | M2, M3, M4 | M0, M1 |
| endogeneity | `stockout_level` none, `price_endogeneity` 1 | M4 | M0, M1, M2, M3 |
| combined | `stockout_level` high, `price_endogeneity` 1 | M4 | M0, M1, M2, M3 |

Per scenario, $R = 100$ markets of 60 products × 365 days are simulated and every model is
refitted on each (study seed 1; each market's seed is derived from the study seed, the scenario
and the market index, so results do not depend on how many worker processes run). For a
parameter with true value $\beta$ and estimates $b_1, \dots, b_R$:

$$
\text{bias} = \bar b - \beta, \qquad
\text{relative bias} = \frac{\bar b - \beta}{\lvert\beta\rvert}, \qquad
\text{RMSE} = \sqrt{\tfrac{1}{R}\textstyle\sum_r (b_r - \beta)^2}, \qquad
\text{coverage} = \tfrac{1}{R}\textstyle\sum_r 1[\beta \in \text{CI}_r]
$$

Bias tests the aim; coverage tests the error bars. A method can be unbiased and still
understate its uncertainty.

### 7.2 Pass rules

Averaged over the six own-price elasticities:

- a model theory expects to be unbiased passes when its mean coverage is in [90%, 98%] and its
  mean $\lvert$relative bias$\rvert$ is at most 5%;
- any other model passes when it is *visibly* biased: mean $\lvert$relative bias$\rvert$ ≥ 10%
  or mean coverage ≤ 80%.

Why a band and not exactly 95%: with 100 markets, the observed coverage of a correct 95%
interval has standard error $\sqrt{0.95 \times 0.05 / 100} \approx 2.2$ points. Studies with
fewer than 50 markets widen both bands by two Monte Carlo standard errors, so a small study is
not failed for noise alone. The same checks run as pytest tests with small $N$.

### 7.3 Results

All 15 checks passed (10 in the default study, 5 in the combined one); no fit failed. The
default study runs in under a minute on a 16-core machine (markets run in parallel processes).

| Scenario | Model | Expected unbiased | Mean $\lvert$rel. bias$\rvert$ | Mean 95% coverage | Check |
|---|---|---|---|---|---|
| censoring | M0 | no | 79.4% | 0.0% | passed (biased) |
| censoring | M1 | no | 13.6% | 69.7% | passed (biased) |
| censoring | M2 | **yes** | **1.2%** | **92.3%** | passed |
| censoring | M3 | **yes** | **3.7%** | **93.2%** | passed |
| censoring | M4 | **yes** | **1.4%** | **96.0%** | passed |
| endogeneity | M0 | no | 73.7% | 0.0% | passed (biased) |
| endogeneity | M1 | no | 20.3% | 49.8% | passed (biased) |
| endogeneity | M2 | no | 20.3% | 49.8% | passed (biased) |
| endogeneity | M3 | no | 19.0% | 51.8% | passed (biased) |
| endogeneity | M4 | **yes** | **0.9%** | **94.5%** | passed |
| combined | M0 | no | 79.5% | 0.0% | passed (biased) |
| combined | M1 | no | 31.6% | 33.5% | passed (biased) |
| combined | M2 | no | 21.2% | 52.2% | passed (biased) |
| combined | M3 | no | 19.6% | 52.0% | passed (biased) |
| combined | M4 | **yes** | **1.5%** | **95.8%** | passed |

M1 and M2 are identical in the endogeneity scenario because it has no stockouts.

Per category (bias / RMSE / coverage of the own-price elasticity):

| Category (truth) | censoring M1 | censoring M2 | censoring M4 | endogeneity M2 | endogeneity M4 |
|---|---|---|---|---|---|
| TVs (−2.2) | +0.36 / 0.43 / 75% | +0.05 / 0.24 / 93% | +0.03 / 0.28 / 99% | +0.42 / 0.46 / 54% | +0.00 / 0.25 / 95% |
| Fridges (−1.6) | +0.19 / 0.35 / 84% | +0.01 / 0.28 / 88% | −0.01 / 0.31 / 93% | +0.41 / 0.47 / 63% | −0.00 / 0.27 / 96% |
| Washing machines (−1.8) | +0.22 / 0.34 / 84% | +0.00 / 0.22 / 94% | −0.02 / 0.28 / 98% | +0.38 / 0.44 / 61% | −0.03 / 0.27 / 96% |
| Air conditioners (−1.5) | +0.09 / 0.29 / 91% | −0.05 / 0.27 / 92% | −0.07 / 0.32 / 95% | +0.38 / 0.44 / 61% | −0.03 / 0.29 / 95% |
| Small kitchen (−2.8) | +0.51 / 0.55 / 24% | +0.01 / 0.13 / 94% | −0.01 / 0.21 / 96% | +0.42 / 0.44 / 13% | +0.01 / 0.23 / 92% |
| Phones (−2.4) | +0.40 / 0.46 / 60% | +0.01 / 0.21 / 93% | −0.01 / 0.27 / 95% | +0.39 / 0.43 / 47% | −0.03 / 0.26 / 93% |

Other parameters, censoring scenario (mean estimate, coverage):

| Parameter (truth) | M1 | M2 |
|---|---|---|
| Black Friday lift $h$ (0.70) | 0.392, 0% | 0.694, 94% |
| Pre-New-Year lift (0.45) | 0.273, 2% | 0.441, 96% |
| $\rho$ (0.40) | 0.330, 78% | 0.399, 95% |
| Low-own-stock flag (0) | −0.181, 0% | +0.004, 96% |

M1 reads capped sales on sold-out promotion and event days as weak demand. It halves the Black
Friday lift and "discovers" that low stock cuts sales by 17% ($e^{-0.181} - 1$) when the true
effect is zero.

M4 pays for its correction with precision: its RMSE is often larger than M2's under censoring
(0.28 against 0.24 for TVs), because the instrument discards all price variation except the
cost-driven part. Unbiased-but-noisier is the right trade only when endogeneity is real, which
is why the app shows both.

### 7.4 Limits the Monte Carlo found

- **The low-stock flag is not perfectly exogenous.** Stock runs low after strong demand, and
  demand shocks persist ($\phi = 0.6$). On full-size default markets (200 × 730,
  `price_endogeneity` 0.5, 32 replications) M2 and M4 put its effect at about +0.013 (truth 0)
  with 84% coverage.
- **Coverage is near the lower edge in some cells**: M2 under censoring covers 88% for Fridges.
  With about 10 products per category, cluster-robust variances are themselves noisy; the
  t critical values help but do not fully fix it.
- **The censored likelihood relies on the distribution's shape** in the tail, unlike M1, whose
  estimating equation needs only the mean to be right. The simulator's shocks are
  lognormal-gamma, not pure gamma, and the bias stayed near 1%, but a very different real
  demand shape could matter.
- **M1's elasticity bias depends on when sell-outs happen** relative to discounts. Promotions
  that cause sell-outs bias it toward zero; clearance (full shelves) pushes the other way.

## 8. The what-if engine

Code: `backend/pricelab/optimize/whatif.py`, `stock.py`, `uncertainty.py`.

### 8.1 Baseline and scenario

The baseline is the product's latest observed inputs before the window: price, list price,
cheapest in-stock competitor price, competitor out-of-stock share, unit cost, and the calendar's
events. The window defaults to the 7 days after the data ends. Stock is the *carry-over*
$\max(s_{\text{last}} - y_{\text{last}}, 0)$, because `stock_on_hand` is the stock at the start
of a day, before its sales. A zero carry-over is treated as "unknown, no cap" with a warning;
otherwise every baseline would sell nothing. No delivery is assumed inside the window. Every
input the user sets replaces the baseline value; empty inputs keep it.

Two inputs are *facts about the shop* rather than levers, so when the data lacks them an entered
value applies to the baseline too: a **unit cost** (notice `cost_from_request`) and a **stock
level** (notice `stock_from_request`; an entered stock of 0 stays scenario-only, since a baseline
that sells nothing leaves nothing to compare). Otherwise the change would partly measure the cost
or the cap itself. When the data does have them, an entered value is a deliberate scenario change.

**Unit cost rule** (the same on every page): each sales row's cost is `own_sales.cost`, with the
products table's `unit_cost` filling rows that have none; a product's cost is the one on its
latest row that has one. Overview, what-if and best price therefore show one cost per product.

### 8.2 One distribution for the window

Daily demand is $Y_t \sim \text{NB}(\mu_t, \theta)$, independent given the parameters. The
window total $D = \sum_t Y_t$ has mean $M = \sum_t \mu_t$ and variance
$V = \sum_t (\mu_t + \mu_t^2/\theta)$. It is approximated by the NB with the same two moments:

$$
\theta_D = \frac{M^2}{V - M} = \theta \frac{(\sum_t \mu_t)^2}{\sum_t \mu_t^2}
$$

This is exact when all days have the same mean (NB variables with the same success probability
add up: the week is then $\text{NB}(T\mu, T\theta)$). For a typical week with daily means
2, 2, 2, 2, 3, 6, 8, the worst relative error of $E[\min(D, s)]$ against the exact convolution
is 1.5% at $\theta = 0.5$ and 0.09% at $\theta = 4$, the simulator's value.

### 8.3 Expected sales under a stock cap

For integer $D$ and stock $s \ge 0$, with $k = \lfloor s \rfloor$:

$$
\min(D, s) = D \cdot 1[D \le k] + s \cdot 1[D > k]
$$

For $D \sim \text{NB}(r, p)$ with $p = r/(r + M)$, the identity
$j \cdot P_r(D = j) = M \cdot P_{r+1}(D = j - 1)$ (same $p$, size one higher) turns the partial
mean into one CDF:

$$
E[\min(D, s)] = M \cdot F^{+}(k - 1) + s \cdot \big(1 - F(k)\big), \qquad
P(\text{stockout}) = P(D > s) = 1 - F(k)
$$

where $F$ is the CDF of $\text{NB}(r, p)$ and $F^{+}$ that of $\text{NB}(r + 1, p)$. Two
incomplete-beta evaluations give the answer whatever the stock. Tests compare it with brute-force
sums (to $10^{-9}$) and a Monte Carlo. Revenue is $p \cdot E[\min(D, s)]$ and profit
$(p - c) \cdot E[\min(D, s)]$.

### 8.4 Parametric bootstrap and paired changes

The fitted model gives $\hat\beta$ (product effects included) and its covariance $\hat\Sigma$.

$$
\beta^{(d)} \sim N(\hat\beta, \hat\Sigma), \quad d = 1, \dots, n \qquad
\text{interval} = \big[ q_{0.025}, q_{0.975} \big] \text{ of } f(\beta^{(1)}), \dots, f(\beta^{(n)})
$$

with $n = 500$ draws for a what-if; the 95% interval runs from the 2.5% to the 97.5% quantile,
read with the approximately median-unbiased rule (Hyndman and Fan's type 8; NumPy's default type 7
pulls extreme quantiles inward and made 100-draw intervals cover a fresh value 93.2% of the time
instead of 94.5%).
The central value is the plug-in $f(\hat\beta)$, not the
mean of the draws: for a log link $E[e^{x'\beta}] > e^{x'\hat\beta}$ (Jensen). The draws are
seeded from (dataset, product, model), so every scenario of a product uses the same draws and
the what-if and best-price pages agree to the last digit. $\theta$ is held at its estimate.

Changes versus the baseline are computed **per draw**:

$$
\Delta^{(d)} = 100 \cdot \frac{f_{\text{scenario}}(\beta^{(d)}) - f_{\text{baseline}}(\beta^{(d)})}{\lvert f_{\text{baseline}}(\beta^{(d)}) \rvert}
$$

Uncertainty the two share (above all the product's base demand) cancels. A no-change scenario
gives exactly 0 in every draw, and the paired interval for a −10% price change is less than 0.3
times the width obtained by combining the two separate intervals.

These intervals describe *parameter* uncertainty: how well the effects are estimated. They are
not prediction intervals for next week's actual sales, which would add the customers'
day-to-day randomness. Measured against the simulator's truth (default market, M4): the 95%
level intervals cover 92% on this market and 94.4% averaged over 20 markets (section 5.2); the
paired 1%-price-cut intervals cover the true
effect in 5 of 6 categories.

## 9. Best price

Code: `backend/pricelab/optimize/best_price.py`, `table.py`.

### 9.1 Objective and guardrails

$$
\pi(p) = (p - c) \cdot E[\min(D(p), s)]
$$

maximised over

$$
\big[\max\big(c(1 + m),\ p_0(1 - x)\big),\ p_0(1 + x)\big]
$$

with today's price $p_0$, the maximum change $x$ (20% by default) and the minimum margin $m$
(0% by default). Never below cost; never further from today's price than the data can support.
If the cost floor is above the upper bound, no price is allowed and the request is refused.

### 9.2 The closed form for constant elasticity

If $E[D(p)] = A p^{\varepsilon}$ with no stock cap ($A > 0$ collects everything that is not
price):

$$
\pi(p) = (p - c) A p^{\varepsilon}
$$

$$
\pi'(p) = A p^{\varepsilon} + (p - c) A \varepsilon p^{\varepsilon - 1}
= A p^{\varepsilon - 1} \big[ p(1 + \varepsilon) - c\varepsilon \big]
$$

Setting $\pi'(p^{\ast}) = 0$:

$$
p^{\ast} = \frac{c\,\varepsilon}{1 + \varepsilon}
$$

Second-order condition:
$\pi''(p) = A \varepsilon p^{\varepsilon-2} \big[ p(1 + \varepsilon) - c(\varepsilon - 1) \big]$.
At $p^{\ast}$, where $p^{\ast}(1+\varepsilon) = c\varepsilon$, this is
$\pi''(p^{\ast}) = A \varepsilon c\, (p^{\ast})^{\varepsilon - 2} < 0$, so $p^{\ast}$ is a maximum.

- **It needs $\varepsilon < -1$.** Only then is $p^{\ast} > c > 0$. For $-1 \le \varepsilon < 0$
  the bracket $p(1+\varepsilon) - c\varepsilon$ is positive for every $p > 0$: profit rises
  with price forever. The search then stops at the upper guardrail with the warning
  `no_interior_optimum`.
- **Lerner rule.** Rearranged, $(p^{\ast} - c)/p^{\ast} = -1/\varepsilon$: with
  $\varepsilon = -2$ the optimal margin is 50% ($p^{\ast} = 2c$).
- **Sensitivity.** $dp^{\ast}/d\varepsilon = c/(1+\varepsilon)^2$ and
  $d\log p^{\ast}/d\varepsilon = 1/(\varepsilon(1+\varepsilon))$. Near $\varepsilon = -1$ this
  explodes: at $\varepsilon = -1.5$, an error of 0.18 in $\varepsilon$ moves the best price by
  about 17%.

### 9.3 Numerical search

The real model has events, competitors and a stock cap, so the optimiser searches numerically:

1. Evaluate profit on an 81-point grid over the guardrail interval, for the point estimates
   and for every bootstrap draw (300 by default) in one vectorised call.
2. Refine the point-estimate optimum with a bounded Brent search between the grid neighbours
   of the best grid point (the grid point stays a candidate, so a maximum at a guardrail is
   returned exactly at the bound).
3. For each draw, fit a parabola through its best grid point and the two neighbours,
   $x^{\ast} = x_1 + h (y_0 - y_2) / \big(2(y_0 - 2y_1 + y_2)\big)$. The 2.5% and 97.5%
   quantiles of the per-draw optima are the **recommended range**.
4. The profit curve's band is the 2.5% and 97.5% quantiles of profit across draws at each
   grid price.

The category table runs the same maths for all products at once: a 41-point grid, two parabola
passes instead of a Brent loop, products in chunks of 25, 100 draws. It agrees with the
single-product optimiser to $2.9 \times 10^{-5}$ of the price and takes about 3 seconds for 200
products with M4. For products with no unit cost in the data, the request can give a
`default_cost_share` $k$: the cost is then assumed to be $k$ times the latest list price, and the
row says so (`cost_assumed`). This is how the real sample, which has no costs, gets a table.

Warnings: `at_guardrail` (the model would go further), `extrapolation` (the recommended price
is outside the prices seen in the data), `thin_price_support` (fewer than 5 observed days within
±5% of the price), `curve_extrapolation`, `no_interior_optimum`, `near_unit_elastic` and
`flat_profit` (section 9.5). The bootstrap does not cover extrapolation risk: it assumes the
model's form is right.

When today's price equals the unit cost, today's profit is 0 and a percentage change has no
meaning: `profit_change_pct` is then null (notice `zero_current_profit`) and the gain is given as
an amount, `profit_gain`, which every result carries (paired over the same draws).

### 9.4 Checks

- **Closed form.** With a constant-elasticity model and no stock cap, the numerical optimum
  equals $c\varepsilon/(1+\varepsilon)$ with a worst relative error of $2.1 \times 10^{-8}$
  over 15 cases ($\varepsilon \in \lbrace -1.2, -1.5, -2, -3.5, -6 \rbrace$, three costs each,
  placed between grid points).
- **Against the simulator's truth** (default market, one product per category, cost set so the
  true optimum equals today's price, no stock cap, ±90% guardrails). Recommended price minus
  true optimum:

| Category | M4 | M2 (biased by endogeneity) |
|---|---|---|
| TVs | −0.9% | +11.2% |
| Phones | −2.3% | +7.0% |
| Small kitchen | −2.6% | +2.7% |
| Washing machines | −3.1% | +24.7% |
| Fridges | −9.2% | +24.9% |
| Air conditioners | −17.4% | +15.4% |

  M4's range covers the true optimum in 5 of 6 categories, M2's in 2 of 6. The two largest M4
  errors are the categories with $\varepsilon$ closest to −1 (Fridges −1.6, Air conditioners
  −1.5), exactly where the sensitivity above is largest. What those errors cost is in 9.5.

### 9.5 The flat peak: price error versus profit given up

A price can be far from the optimum while the profit is nearly the same, because the profit
curve is flat at its peak ($\pi'(p^{\ast}) = 0$). Write the price as $p = p^{\ast} e^{u}$ ($u$ is the
log price error, about the percentage error) and use $c = p^{\ast}(1+\varepsilon)/\varepsilon$
from 9.2. For constant elasticity the profit ratio is exactly

$$
\frac{\pi(p^{\ast} e^{u})}{\pi(p^{\ast})} = \big(1 + \varepsilon - \varepsilon e^{u}\big)\, e^{\varepsilon u}
\approx 1 - \tfrac12\, \varepsilon(1+\varepsilon)\, u^2 ,
$$

so the share of profit given up is about $\tfrac12 \varepsilon(1+\varepsilon) u^2$: quadratic in the
price error, and *smallest* exactly where the price is hardest to estimate ($\varepsilon$ near
−1, where $\varepsilon(1+\varepsilon) \to 0$). At $\varepsilon = -1.5$ a 17% price error costs about
1.4% of profit; at $\varepsilon = -3$, a 6% error already costs 1%.

**Measured** (same setting as 9.4; profit given up = 1 − true profit at the recommended price /
true profit at the true optimum):

| Category | true $\varepsilon$ | M4 $\hat\varepsilon$ | price vs truth | profit given up | true optimum in near-optimal range |
|---|---|---|---|---|---|
| Air conditioners | −1.5 | −1.68 | −17.4% | 1.56% | no |
| Fridges | −1.6 | −1.70 | −9.2% | 0.48% | yes |
| Washing machines | −1.8 | −1.85 | −3.1% | 0.08% | yes |
| TVs | −2.2 | −2.22 | −0.9% | 0.01% | yes |
| Phones | −2.4 | −2.48 | −2.3% | 0.09% | yes |
| Small kitchen | −2.8 | −2.94 | −2.6% | 0.19% | yes |

M4 gives up 0.40% of profit on average (M2, biased by endogeneity: 1.30%, at most 2.91%). The
quadratic approximation is within 12% of every exact loss. In the realistic setting (each
product's own cost, ±20% guardrails, all 200 products) M4 gives up 0.026% on average and 0.19%
at most, and 81% of its recommendations equal the true constrained optimum.

**What the page shows.** The *near-optimal range* is every price whose point-estimate profit is
within 1% of the best: grown from the best grid point while the curve stays above
$\pi_{\max} - 0.01\lvert\pi_{\max}\rvert$, with each edge placed by linear interpolation. By the
formula above its half-width is about $u = \sqrt{0.02 / (\varepsilon(1+\varepsilon))}$: ±10% at
$\varepsilon = -2$, ±16% at −1.5. Two notices use it:

- `flat_profit` (info) when the range spans at least 20% of the best price, which for constant
  elasticity means $-2 < \varepsilon < -1$: the exact price matters little for profit;
- `near_unit_elastic` (warning) when $-1.75 < \hat\varepsilon < -1$: an elasticity error of 0.1 then
  moves $p^{\ast}$ by 7.6% or more (from $d\log p^{\ast}/d\varepsilon = 1/(\varepsilon(1+\varepsilon))$), so the
  recommended range is wide. On the simulated market it flags exactly the two categories with the
  largest price errors. On the real sample (M2) four of six categories have
  $\hat\varepsilon$ between −1.21 and −1.00, so most of its products carry it.

## 10. Accuracy backtest

Code: `backend/pricelab/models/accuracy/`.

### 10.1 Time split

The data is split by time, never at random (a random split lets a model interpolate from the
future). With the last date $T$, a test window of $H$ weeks (8 by default) and $R$ rolling
origins (1 by default), fold $r$ tests on the $r$-th of the last $R$ blocks of $7H$ days and
trains on everything before it (an expanding window). Every model is refitted per fold and the
errors are pooled. The first fold needs at least 56 days of training data. A history too short
for the requested window gets the longest whole number of weeks that fits (at least 2) and an
info notice `holdout_shortened`; the 90-day real sample gets 4 weeks.

This is a *conditional* forecast: all models receive the actual test-period prices, competitor
prices, stock and calendar. It measures "how well does the model predict sales given the prices
we set", which is the pricing question. It is not a blind forecast, which would also have to
forecast competitor prices.

### 10.2 The three models

1. **Seasonal naive.** $\hat y(T+h) = y(T + h - m(k+1))$ with $k = \lfloor (h-1)/m \rfloor$:
   the same weekday last year ($m = 364$) when a year of history exists, otherwise the last
   training week repeated ($m = 7$). Never test-period data. Capped at stock.
2. **The GLM** (M2, falling back to M1 without stock data), fitted on the training cut by the
   same code as the Drivers page. Its point forecast is the plug-in expected *sales*
   $E[\min(D, S)]$ (section 8.3 with one day), not demand: dropping sold-out days would select
   on the outcome.
3. **LightGBM** with a Poisson objective, $L(y, \hat y) = 2[y \log(y/\hat y) - (y - \hat y)]$,
   on the same inputs plus product id and category as categorical features. Its event columns
   hold the GLM's event exposure with build-up, not 0/1 flags. It is trained on sales, with own
   stock as a feature, and capped at stock. Early stopping on the last training weeks (patience
   100 rounds), then a refit on all training data with the chosen number of trees.

### 10.3 Metrics

For actual $y_i$ and forecast $\hat y_i$ over the $n$ test product-days:

$$
\text{WAPE} = \frac{\sum \lvert y_i - \hat y_i \rvert}{\sum y_i}, \quad
\text{MAE} = \frac{\sum \lvert y_i - \hat y_i \rvert}{n}, \quad
\text{RMSE} = \sqrt{\frac{\sum (y_i - \hat y_i)^2}{n}}, \quad
\text{bias} = \frac{\sum (\hat y_i - y_i)}{\sum y_i}
$$

WAPE, not MAPE: many product-days sell zero, and MAPE divides by each day's sales.

### 10.4 Interval coverage on counts (PIT-weighted)

Sales are integers, so no interval with whole-number edges holds exactly 80%: a correct model
counted naively over-covers (about 88% for "80%" intervals on slow sellers). PriceLab lets edge
values count partly. With the predictive CDF $F$, the observation $y$ owns the slice
$[F(y-1), F(y)]$ of probability space, and the central interval of level $1-\alpha$ owns
$[\alpha/2, 1 - \alpha/2]$. The row's coverage weight is

$$
w = \frac{\big\lvert [F(y-1), F(y)] \cap [\alpha/2, 1-\alpha/2] \big\rvert}{F(y) - F(y-1)}
$$

If $F$ is the true distribution, the slices tile $[0, 1]$ and $E[w] = 1 - \alpha$ exactly, at
any sales volume (the non-randomised PIT of Czado, Gneiting and Held). The GLM's predictive CDF
of sales is $F_D(k)$ below the stock and 1 from the stock upward, averaged over 200 parameter
draws: $F(k) \approx \frac{1}{200}\sum_j F(k \mid \mu(\beta_j))$.

LightGBM's intervals are **normalised split-conformal**. On the early-stopping slice, with
out-of-sample predictions $\hat y$:

$$
\sigma(\hat y) = \sqrt{\hat y + \hat\phi \hat y^2 + \tfrac14}, \qquad
s_i = \frac{\lvert y_i - \hat y_i \rvert}{\sigma(\hat y_i)}, \qquad
q = s_{(\lceil (n+1)(1-\alpha) \rceil)}
$$

with $\hat\phi = \max(0, \sum[(y - \hat y)^2 - \hat y]) / \sum \hat y^2$ by moments. A new row
gets $[\max(0, \hat y - q\sigma),\ \min(\hat y + q\sigma, \text{stock})]$. If validation and test
rows are exchangeable this covers with probability at least $1 - \alpha$. Time series are not
quite exchangeable, so the backtest measures coverage instead of trusting the theorem.

### 10.5 Results

**Simulated, default market** (200 products × 730 days, 8 test weeks, 11,200 test product-days
from 2025-11-05 to 2025-12-30, which include Black Friday and the pre-New-Year rush):

| Model | WAPE | Bias | 80% / 95% coverage |
|---|---|---|---|
| Seasonal naive | 86.7% | −16.4% | n/a |
| GLM (M2) | 58.2% | −0.7% | 80.1% / 95.1% |
| LightGBM | 58.9% | −6.1% | 80.1% / 94.2% |
| Oracle (true $\lambda$ incl. the hidden shock, true $\theta$) | 56.3% | −0.6% | 80.1% / 95.0% |

The GLM is within a few percent of an oracle that knows the true demand of every product-day,
so most of the remaining error is negative-binomial noise no model can remove. The simulator
*is* a log-linear NB model, so the GLM has the true shape here; on real data with bends it does
not know, the trees can win. LightGBM's conformal intervals are right on average but not per
group: its 80% intervals cover 88% for slow sellers and 73% for fast ones, while the GLM's stay
close to 80% for slow, middle and fast sellers alike. With two rolling origins (22,400 test
product-days) the picture is the same: WAPE 88.9% (naive), 61.8% (GLM), 62.5% (LightGBM),
59.8% (oracle).

**Real sample** (FreshRetailNet extract, 300 series, test window shortened to 4 weeks,
2024-05-29 to 2024-06-25, 8,400 test product-days):

| Model | WAPE | Bias | 80% / 95% coverage |
|---|---|---|---|
| Seasonal naive (last training week) | 0.482 | −0.015 | n/a |
| GLM (M2) | 0.530 | +0.319 | 70.1% / 86.3% |
| LightGBM | 0.404 | −0.009 | 72.0% / 90.9% |

Here the trees win and every interval under-covers. The GLM over-forecasts (+32%) for a
specific reason: the sample has stockout flags but no stock levels, so the GLM forecasts
*demand*, and 47% of the sample's product-days are flagged as sold out, where sales fall short
of demand. The trees learn "sold out, low sales" from the data directly.

## 11. The reverse model: competitor discounts

Code: `backend/pricelab/models/reverse/`. Runs only when there is a competitor table.

### 11.1 Definitions

- **Discount depth** of competitor $k$ on product $i$, day $t$: $1 - \text{price}/\text{list}$,
  clipped to [0, 1]. Without a list price, the reference is the competitor's highest price for
  the product over the previous 28 days (past data only, so no leakage).
- **A discount week**: competitor $k$ sold at least one product of category $c$ at least 20%
  below list price on at least one day of the week. The threshold is configurable. It was 5% at
  first, and that was degenerate on the default simulated market: frequent small markdowns made
  99.8% of all competitor-category weeks (and 100% of the test window) "discount weeks", so there
  was nothing to forecast and AUC was undefined. At 20%, 18.5% of all weeks qualify (45.5% of the
  test window, which holds Black Friday and the New Year season). The app warns when the share of
  discount weeks is above 95% or below 5% and suggests the threshold whose share is closest
  to one half.
- Weeks are anchored on the last data date; the forecast covers the next 2 weeks by default.

### 11.2 What drives their discount depth

A fixed-effects regression at the competitor × product × week level:

$$
\text{depth}_{kiw} = a_{ki} + \sum_j \beta_j x_{j,kiw} + e_{kiw}
$$

Regressors: weeks to the next retail event (capped at 8), the share of the week inside an event
and of *last* week inside an event, one `pre_event` slope per competitor (share of the week in
the 14 days before an event), one `rivals_discount_lag` slope per competitor (other competitors'
depth last week), the competitor's own depth last week, our own depth last week, their
out-of-stock share last week, weeks since their last discount (capped at 26), and quarter
dummies. Everything is lagged or known in advance. The pair effects $a_{ki}$ are removed by
demeaning (Frisch-Waugh-Lovell).

Standard errors are clustered two ways, by competitor-product pair and by week
(Cameron-Gelbach-Miller):

$$
V = V_{\text{pair}} + V_{\text{week}} - V_{\text{pair} \cap \text{week}}, \qquad
V_G = c_G (X'X)^{-1} \Big[\sum_g (X_g' e_g)(X_g' e_g)'\Big] (X'X)^{-1}, \quad
c_G = \frac{G}{G-1}\frac{N-1}{N-K}
$$

with $t$ intervals on $\min(G_{\text{pair}}, G_{\text{week}}) - 1$ degrees of freedom.

Two controls were found necessary on simulated markets, where the truth is known (our
discounts and their stock have no true effect; leaders copy no one). Without the lagged event
share, our own lagged discount looked like it made competitors discount less, significant in 5
of 10 markets; with both controls, 1 of 10. Without the competitor's own lagged depth, leaders
looked like followers in 17 of 20 cases; with it, 2 of 20, while followers stay significant in
20 of 20. With the own lag in the model, `rivals_discount_lag` reads as Granger-style
predictability beyond the competitor's own persistence. It is a timing pattern, not proof of
copying: two leaders with different lead times can look like one following the other.

On the default simulated market (20% threshold, percentage points of depth):

| Term | Rival A (leader) | Rival B (follower) | Rival C (follower) | Rival D (leader) |
|---|---|---|---|---|
| `pre_event` | +5.3 [3.6, 6.9] | +1.9 [0.5, 3.3] | +3.3 [1.2, 5.4] | +3.8 [2.2, 5.4] |
| `rivals_discount_lag` (per unit depth) | 0.07 [0.02, 0.13] | 0.36 [0.25, 0.47] | 0.27 [0.18, 0.36] | 0.00 [−0.03, 0.04] |

`our_discount_lag` is −0.004 [−0.014, 0.007] and `stock_signal` about 0, both correctly near 0.

### 11.3 The forecast

Each row is (competitor $k$, category $c$, origin week $o$, horizon $h$). Features come from
weeks up to $o$ only (last week's discount, the discount share over the last 4 and 13 weeks,
weeks since the last discount, last week's depth, other competitors' discount share, our own
depth, their out-of-stock share), plus calendar facts about the target week, which are known in
advance. A sabotage test scrambles every price, stock flag and sale after a cut date and checks
that features at origins up to the cut are bit-for-bit unchanged; a deliberately leaky feature
makes it fail.

Four models are backtested on the last 12 weeks:

- **Base rate**: the cell's historical share of discount weeks with a Jeffreys prior,
  $(\text{positives} + \tfrac12)/(\text{weeks} + 1)$, so no cell gets probability exactly 0.
- **Same week last year**: 0 or 1.
- **Logistic regression**, L2-penalised on standardised columns, with competitor and category
  indicators, competitor-specific slopes for the event and follow-the-rivals features, and a
  per-competitor lead-time profile (indicators for an event starting within one week, and
  within one to two weeks).
- **LightGBM** classifier, trees chosen by early stopping on the last fifth of the training
  weeks.

Scores: Brier $= \frac1n \sum (p_i - y_i)^2$; log loss; AUC computed exactly by the
Mann-Whitney formula $\text{AUC} = (R_{\text{pos}} - n_{\text{pos}}(n_{\text{pos}}+1)/2)/(n_{\text{pos}} n_{\text{neg}})$;
calibration in 10 bins. The forecasting model is the one with the **lowest Brier score**,
because Brier is a proper scoring rule (it rewards calibration and sharpness), while AUC only
measures ranking. The expected depth given a discount comes from a ridge regression on discount
weeks, clipped to [threshold, 95%].

### 11.4 Results (simulated)

Default market, 20% threshold, 576 test cells:

| Model | AUC | Brier |
|---|---|---|
| Base rate | 0.458 | 0.342 |
| Same week last year | 0.870 | 0.135 |
| Logistic regression | 0.964 | 0.075 |
| LightGBM (chosen) | 0.964 | 0.068 |

Over ten 60-product simulated markets, both learned models beat both baselines on AUC and Brier
in all ten (mean AUC 0.97 logistic, 0.98 LightGBM, 0.91 last year, 0.54 base rate). These are
simulated leaders and followers; the real sample has no competitor data, so the reverse model
has not been run on real data.

## 12. Data import rules

Code: `backend/pricelab/ingest/`. The validation report the user approves and the dataset that
is built come from the same function, so the report describes exactly the fixes applied.

### 12.1 Tables and formats

| Table | Required columns | Optional columns |
|---|---|---|
| `own_sales` (required) | `date`, `product_id`, `units_sold`, `price` | `original_price`, `stock_on_hand`, `cost`, `stockout` |
| `competitor_prices` | `date`, `competitor`, `product_id`, `price` | `original_price`, `in_stock` |
| `products` | `product_id` | `category`, `brand`, `name`, `unit_cost` |
| `calendar` | `date`, `event` | `kind` |

Files: CSV/TSV/TXT (encodings UTF-8, UTF-8 with BOM, UTF-16, cp1251, latin-1; delimiter
sniffed; title lines skipped), XLSX/XLSM and XLS, up to 100 MB. Without a calendar the built-in
Georgian retail calendar is used (public holidays including Orthodox Easter by Meeus' Julian
algorithm, plus Black Friday, the pre-New-Year window, Valentine's Day and back to school).

### 12.2 Column mapping

For each pair (schema column, uploaded column), a name score $n$ (exact name 1.00; known
synonym, including Georgian and Russian, 0.90; all words of a synonym present
$0.60 + 0.20 \times$ word share; fuzzy similarity $r \ge 0.75$ gives $0.75r$, never for yes/no
flags) is combined with a content score $c$ (the share of the first 500 values that parse as
the target type):

$$
\text{score} = n \times (0.4 + 0.6\,c)
$$

Pairs below 0.45 are not proposed. The final assignment is a one-to-one maximum-weight
bipartite matching (the Hungarian algorithm), so no uploaded column feeds two targets.

### 12.3 Parsing

- Decimal mark decided per column by votes of unambiguous values (`12,5` and `1.299,50` vote for
  a comma; `1,299` alone is read with a decimal point). Currency signs and parentheses are
  handled; Excel serial dates are converted.
- Day-first versus month-first, when every day number is 12 or less: both readings are tried
  and the one whose sorted distinct dates are more regular wins (regularity = share of steps
  equal to the most common step). A tie defaults to day-first with a warning.
- Frequency: the mode of the steps between a product's consecutive dates (1 = daily,
  7 = weekly, otherwise irregular).

### 12.4 Validation

Errors only when the data cannot be used (required column missing, no sales table, fewer than
two dates). Otherwise warnings that state the fix applied, or that nothing was changed:

| Rule | Fix |
|---|---|
| Missing required value, unreadable value | row dropped |
| Negative units, price ≤ 0 | row dropped |
| Price > list price | list price raised to the price (excess ≤ 0.01% is rounding and clipped silently) |
| Exact duplicate rows | copies dropped (they double-count sales and shrink standard errors) |
| Several rows per (date, product) | summed, price weighted by units; files where more than half the rows share a key are treated as finer-grained (per store or per sale) |
| More than 20% of rows sell more than the stock | stock treated as closing stock and converted: opening = closing + sold |
| Dates missing inside a product's range | reported, not filled (exports that drop zero-sales days inflate demand and shrink elasticities) |
| Product with under 30 days | info only |
| Competitor rows for products we do not sell | dropped |
| Units vary less than counts can (variance/mean below 0.7) | reported, not changed (the NB models cannot fit under-dispersed data) |

### 12.5 The real sample's adapter

FreshRetailNet-50K has no absolute prices and a normalised sales unit. The adapter
(`ingest/freshretailnet.py`) maps one store-product series to one product, sets the list price
to 1.0 and the price to the published `discount` ratio, flags a day as sold out when it has at
least one out-of-stock hour between 6:00 and 22:00 (46.8% of product-days), turns holiday runs
that contain a weekday into events (the source flag also marks every weekend, which the
day-of-week terms already cover), and sets **units sold = 10 × `sale_amount`**. In the published
scale the median per-series variance/mean ratio is 0.21, which no count distribution allows, and
the NB models did not converge. Times 10 (the recording step), 98% of values are whole numbers
and the ratio is 2.1. Under a log link a constant factor is absorbed by the product effects, so
elasticities and lifts do not depend on it; only sales and revenue levels do.

On this sample M2's per-category elasticities run from −1.00 to −3.49 (for example −1.01
[−1.39, −0.64] and −3.49 [−4.09, −2.89]) against M1's −0.75 to −2.79: correcting for the
sold-out days makes demand look more price-sensitive in five of the six categories, as censoring
theory predicts (the sixth, Category 20, moves from −1.23 to −1.18). The Labour Day lift is
+9.2% [+4.3%, +14.4%]. The source's promotion
flag has no column in the schema, and promotions move with discounts, so these price effects
probably include some promotion lift (omitted-variable bias).

## 13. Limitations

Stated plainly, with the numbers that show them:

1. **Level intervals cover about 94%, not 95%.** Intervals on demand, sales, revenue and profit
   levels (M4) contain the true expected demand for 94.4% of products averaged over 20 default
   simulated markets, and 92% on the default market itself (its shared coefficient errors happen
   to point one way). Stockouts make the level about 0.2% low. Changes and best-price ranges are
   not affected.
2. **The low-stock flag has a small positive bias**: about +0.013 (truth 0) with 84% coverage on
   full-size simulated markets, because stock runs low after strong demand and shocks persist.
3. **M4 needs a cost column** that varies within products. Without it (as in the real sample)
   the primary model is M2, which cannot correct price endogeneity. On the default simulated
   market (`price_endogeneity` 0.5), M2's 1%-price-cut effect is too small in all 6 categories.
4. **The NB models do not converge on under-dispersed data** (variance below the mean, for
   example sales recorded in kg). The importer warns; the real sample is scaled ×10 for this
   reason. There is no Poisson or quasi-likelihood fallback.
5. **The best price is very sensitive when $\varepsilon$ is near −1.** On the default simulated
   market M4's recommendation is 9% low for Fridges and 17% low for Air conditioners, against
   0.9-3.1% for the four more elastic categories. The profit given up is small (0.48% and 1.56%,
   section 9.5), and the page warns (`near_unit_elastic`, `flat_profit`), but the price itself
   is uncertain there.
6. **Assumed costs are assumptions.** The category table's `default_cost_share` (cost = a share
   of the list price) makes a table possible without cost data; its recommendations are only as
   good as that share.
7. **The competitor forecast needed a 20% threshold.** At 5% it was degenerate on the simulated
   market. The right definition depends on how a market discounts.
8. **Competitor reactions are not modelled.** The optimiser holds competitor prices fixed. A
   follower that matches our cut would change the answer.
9. **No cannibalisation, no restocking inside a scenario window, independent days.** Real demand
   shocks persist, so real weekly totals vary more than the model says and stockout
   probabilities are somewhat understated.
10. **The backtest is conditional** on the true test-period prices. A blind forecast would be
    worse.
11. **Coverage is marginal, not conditional.** LightGBM's 80% intervals cover 80% overall on the
    default market but 73% for fast sellers. On the real sample, every interval under-covers.
12. **The real sample is not the target domain.** It is fresh grocery from China over 90 days,
    with 47% of product-days flagged as sold out, no competitor data, no costs and an omitted
    promotion flag. Its numbers say nothing about electronics.
13. **Simulation proves the method, not the market.** Every "recovers the truth" claim above is
    about simulated data, whose structure matches the models' assumptions more closely than any
    real market will.

## 14. References

- Cameron, A. C., Gelbach, J. B., Miller, D. L. (2011). Robust inference with multiway
  clustering. *Journal of Business & Economic Statistics* 29(2).
- Czado, C., Gneiting, T., Held, L. (2009). Predictive model assessment for count data.
  *Biometrics* 65(4).
- DerSimonian, R., Laird, N. (1986). Meta-analysis in clinical trials. *Controlled Clinical
  Trials* 7(3).
- Duan, N. (1983). Smearing estimate: a nonparametric retransformation method. *JASA* 78(383).
- Hyndman, R. J., Fan, Y. (1996). Sample quantiles in statistical packages. *The American
  Statistician* 50(4).
- Kiefer, N. M., Vogelsang, T. J. (2005). A new asymptotic theory for
  heteroskedasticity-autocorrelation robust tests. *Econometric Theory* 21(6).
- Lei, J., G'Sell, M., Rinaldo, A., Tibshirani, R. J., Wasserman, L. (2018). Distribution-free
  predictive inference for regression. *JASA* 113(523).
- Morris, C. N. (1983). Parametric empirical Bayes inference: theory and applications. *JASA*
  78(381).
- Murphy, K. M., Topel, R. H. (1985). Estimation and inference in two-step econometric models.
  *Journal of Business & Economic Statistics* 3(4).
- Newey, W. K., West, K. D. (1987). A simple, positive semi-definite, heteroskedasticity and
  autocorrelation consistent covariance matrix. *Econometrica* 55(3).
- Nickell, S. (1981). Biases in dynamic models with fixed effects. *Econometrica* 49(6).
- Petrin, A., Train, K. (2010). A control function approach to endogeneity in consumer choice
  models. *Journal of Marketing Research* 47(1).
- Rivers, D., Vuong, Q. H. (1988). Limited information estimators and exogeneity tests for
  simultaneous probit models. *Journal of Econometrics* 39(3).
- Staiger, D., Stock, J. H. (1997). Instrumental variables regression with weak instruments.
  *Econometrica* 65(3).
- Wang, Y., Gu, J., Long, L., Li, X., Shen, L., Fu, Z., Zhou, X., Jiang, X. (2025).
  FreshRetailNet-50K: a stockout-annotated censored demand dataset for latent demand recovery
  and forecasting in fresh retail. arXiv:2505.16319.
