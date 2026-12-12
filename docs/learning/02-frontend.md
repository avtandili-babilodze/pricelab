## Part 2: the frontend, showing numbers with their uncertainty

The frontend is the part people see. It turns the backend's JSON into nine screens: Data,
Overview, Drivers, What-if, Best price, Competitor forecast, Accuracy, Validation and Export, plus
an "Explain with AI" side panel. It is a React single-page app (Vite, TypeScript, Tailwind,
shadcn/ui, TanStack Query, React Router, Recharts), tested with Vitest and Testing Library, and it
can run with no backend at all, on mock data (`npm run dev:mock`).

The one rule behind every screen: **a number is never shown without its uncertainty**. An
elasticity is "-2.21 (-2.53 to -1.90)", never just "-2.21". The visual mark for that, a dot on a
whisker, is even the app's logo.

### 1. Architecture in five pieces

```
backend pydantic models ──gen_contract.py──▶ src/api/schema.gen.ts   (types, never edited by hand)
                                              │
src/api/client.ts     request() on fetch, ApiError {status, code, detail}
src/api/endpoints.ts  one function per operation id (getDrivers, runWhatIf, ...)
src/api/queries.ts    TanStack Query hooks + query keys (the cache)
src/api/jobs.ts       job polling: start, poll every second, cancel, refresh
src/mocks/            MSW: the same endpoints answered from contract/examples/*.json
src/pages/            one file per screen; src/components/charts: the charts
```

**Contract-generated types.** The backend describes every request and response with pydantic
models. A script turns them into an OpenAPI file and then into TypeScript types. The frontend
derives its function signatures from those types:

```ts
export type ResponseOf<Op extends keyof operations> = JsonContent<operations[Op]['responses'][200 | 201 | 202]>
export const getDrivers = (id: string) => request<ResponseOf<'get_drivers'>>('GET', `/datasets/${id}/analyses/drivers`)
```

If the backend renames a field, `npm run typecheck` fails at every place that used it. In game
terms: the network protocol is generated from one schema on both client and server, so they
cannot drift apart silently.

**Query caching (TanStack Query).** Every GET is a *query* with a *key*, for example
`['dataset', id, 'analysis', 'drivers']`. The library keeps the answer in a cache under that key,
shares it between components, and refetches it when it is *invalidated*. When a drivers job
finishes, the app invalidates that key and every component showing drivers updates itself. It
also invalidates `['dataset', id, 'scenario']`, because every what-if and best-price answer was
computed from the old fit. Keys start with the dataset id, so data of two datasets never mixes.

What-if and Best price are POST requests, but their answer depends only on the request body, so
they are cached as queries keyed by the body. Moving a slider changes the key; the previous answer
stays on screen (faded) until the new one arrives (`placeholderData: keepPreviousData`), so the
layout never jumps. Slider input is *debounced* (350 ms): a request goes out only after the
value stops changing, like waiting for the player to release the stick before path-finding.

Errors are typed. The backend always answers errors as `{"detail": "...", "code": "..."}`; the
client turns them into `ApiError {status, code, detail}`. Pages branch on the code, not on text:
`analysis_not_ready` (409) shows a "not run yet" state with a Run button; `not_found` shows "this
dataset does not exist"; `ai_cap_reached` (402), `ai_failed` (502) and `ai_unavailable` (503)
each get their own sentence in the AI panel. 4xx answers are never retried (retrying "not ready"
only delays the empty state); network errors and 5xx get two retries.

**Job polling.** Fitting models and Monte Carlo runs take seconds to minutes, so they run as
background jobs. It is a small state machine:

```
POST .../analyses/drivers  ─▶ queued ─▶ running (progress 0..1, message) ─▶ succeeded | failed | cancelled
                                 ▲ GET /jobs/{id} about once a second ┘
```

`useJob(jobId)` is a query whose `refetchInterval` is 1000 ms while the state is not final and
`false` once it is, so polling stops by itself. When the job reaches a final state, an effect
calls `onFinished` exactly once, which invalidates the result queries. Cancel is
`POST /jobs/{id}/cancel`; the job stops at its next progress report, and the poll shows
"cancelled". If the page is reloaded mid-run, the dataset summary says the analysis is `running`
with its `job_id`, and polling resumes from there.

**Mocks (MSW).** Mock Service Worker intercepts `fetch` calls (with a service worker in the
browser, with an interceptor in Node tests) and answers them from `contract/examples/*.json`, the
same example files the backend's contract test validates against its models. A small stateful
`MockBackend` keeps what a real server keeps: which datasets exist, which analyses have run,
jobs that go queued → running → succeeded on successive polls. So the UI never special-cases
mock data: "not run yet" appears because the mock answers 409 exactly as the backend would.
When the real backend replaces the mocks, the shapes are identical.

**Routing.** The current dataset is part of the URL (`/d/:datasetId/drivers`), and so is the
chosen product (`?product=P001`), so every view can be bookmarked and survives a reload. In
production, FastAPI serves `index.html` for these paths and React Router takes over. Each page is
a separate code-split chunk.

### 2. Key UI decisions

- **Every page asks a question and answers it.** The title is the question the page answers
  ("What moves sales?"), and the first sentence is the answer computed from the result, with its
  interval ("a 1% price cut lifts sales by about 2.8% (2.5% to 3.1%) for Small kitchen"). Then
  come the evidence (charts) and the details (tables). A reader gets the claim, the evidence and
  the method, in that order.
- **One white sheet per page,** sections divided by hairlines instead of a grid of identical
  cards. It reads like a lab report rather than a dashboard.
- **Colour is for data only.** The interface is ink on cool grey with one blue for interaction.
  Chart colours come from a validated categorical palette, checked with a script for colour-blind
  separation (worst adjacent pair ΔE 11.8 under simulated protanopia/deuteranopia) rather than by
  eye. A model keeps its colour on every page (M2 is always the same aqua), so filtering never
  repaints the survivors. Pass/fail always comes with an icon and a word, never colour alone.
- **Honesty labels.** Simulated data wears a hatched "Simulated data" badge on every result page
  (the hatch is a texture, so it survives greyscale and colour blindness). Missing inputs are
  stated: "No competitor data: competitor terms are dropped from the models."
- **Every chart has a table twin.** A switch above each chart shows the same numbers as a table,
  so no value is only reachable by hovering, and screen readers get real data.
- **Typography.** Instrument Sans (a variable font with a width axis): narrow and tight for page
  titles, normal width for text, tabular figures in tables and on axes so digits line up.
  Georgian AI text is marked `lang="ka"` and set in Noto Sans Georgian, which has the glyphs.
- **Empty, loading and error states are designed,** not left blank: skeletons while loading,
  an explanation plus a Run button when an analysis has not run, the server's own error message
  plus "Try again" when something fails.

### 3. How each chart encodes the statistics

**A 95% interval.** The backend computes, for each estimate, an interval [lo, hi] by a procedure
that, if the whole study were repeated many times, would contain the true value in about 95% of
repetitions. It does *not* mean "95% probability the truth is in this particular interval" (that
is a Bayesian statement). Narrow interval: the data pin the value down; wide: they do not.

**Forest plot** (Drivers, Validation, competitor drivers). One row per parameter, one dot per
model, a horizontal whisker from lo to hi.

```
TVs      ◇   ●──────┤        ◇ = true value (simulated data only)
             ├──●──┤         ● = estimate, whisker = 95% interval
                    ┆        ┆ = reference line (0 = no effect, -1 = unit elastic)
```

- If a whisker does not cross the reference line, the effect differs from it at the 5% level.
- For elasticities the reference is ε = -1. Left of it, demand is elastic: a price cut raises
  revenue. The best-price formula below only works there.
- On simulated data the diamond is the truth. A diamond inside a whisker means that interval
  "covered" the truth. One market is one draw, so a single miss proves little; the Monte Carlo
  section measures how often it happens.
- Naive vs. corrected toggle: M0/M1 against M2/M3/M4. On the simulated market you can watch the
  naive estimates sit right of the truth (pulled toward zero) and the corrected ones sit on it.

**Elasticity and lifts.** The demand models use a log link: log E[sales] = ... + ε·log(price) +
b·event + ... So:

- ε is an elasticity: a 1% price change changes expected sales by about ε%. A 1% *cut* changes
  them by about -ε%, so the "lift from a cut" interval is the ε interval with the sign flipped
  (and the ends swapped).
- An event coefficient b multiplies demand by exp(b). The page shows it as a percentage,
  100·(exp(b) - 1), and transforms the interval ends the same way. That is valid because exp is
  increasing: if P(lo ≤ b ≤ hi) = 0.95 then P(exp(lo) ≤ exp(b) ≤ exp(hi)) = 0.95 too. (The point
  estimate exp(b̂) is not unbiased for exp(b), but the interval is exact under the transform.)

**What-if comparison.** Baseline and scenario are shown as two interval glyphs on a shared axis
per outcome, plus the change in % with its own interval. The intervals come from a *parametric
bootstrap*: draw the coefficients many times from their estimated distribution (mean = estimate,
covariance = estimated covariance matrix), compute the outcome for each draw. The change is
computed *per draw* (paired), so its interval is narrower than comparing the two outcome
intervals by eye would suggest: most of the parameter uncertainty moves both numbers together.

**Profit curve** (Best price). profit(p) = (p - c) · E[sales(p)], the line; the band is the 2.5%
and 97.5% points of profit over bootstrap draws at each price. For constant elasticity,
E[sales] = A·p^ε, and setting the derivative to zero:

```
d/dp [(p - c)·A·p^ε] = A·p^(ε-1)·(p + ε(p - c)) = 0   ⇒   p* = c·ε / (1 + ε)
```

which is a maximum only when ε < -1 (for ε ≥ -1 profit keeps rising with price, so there is no
best price). The page prints this closed-form price next to the numerical optimum as a check. Grey
zones are prices never seen in the data: there the curve is an extrapolation, and the guardrails
(max change, min margin) keep the search out of the worst of it. The blue wash is where the best
price falls across bootstrap draws: the uncertainty of the decision, not just of the profit.

**Heatmap** (Competitor forecast). Competitors in rows, categories in columns, one panel per
upcoming week; colour is one sequential hue, light = unlikely, dark = likely. Each cell prints its
probability, so colour is never the only channel. Hover gives the expected discount depth and the
historical base rate, the number to beat.

**AUC and Brier score.** AUC is the probability that a randomly chosen week *with* a discount gets
a higher forecast than a randomly chosen week *without* one (0.5 = coin flip, 1 = perfect
ranking). Brier = mean of (p - y)² over forecasts p and outcomes y ∈ {0, 1}; it punishes both bad
ranking and bad calibration. Both are shown next to two baselines (the base rate, and "same week
last year"), because a score means little without something to beat.

**Calibration plot.** Forecasts are grouped into bins by predicted probability; each dot is a
bin's mean forecast (x) against how often a discount actually happened in it (y). On the diagonal,
"30%" really means 30%. Above the diagonal the model is too cautious, below it too confident. A
model can rank well (high AUC) and still be badly calibrated, which is why both are shown.

**Accuracy page.** WAPE = Σ|actual - predicted| / Σ actual (the share of volume missed), bias =
Σ(predicted - actual) / Σ actual (positive = over-forecasting). The coverage chart puts the
nominal level (dashed tick) next to the observed coverage (dot): a 95% prediction interval should
contain about 95% of the actual values. LightGBM may forecast slightly better while its intervals
cover less; the regression explains (its coefficients are elasticities with intervals), the
feature importances only say what the tree model used.

**Monte Carlo coverage glyph** (Validation). For each scenario and model, the share of simulated
markets whose 95% interval contained the truth, on a 0-100% track with the pass band 90-98%
shaded. Why a band and not exactly 95%? With N = 100 markets, the observed coverage of a correct
95% interval is itself random, with standard error √(0.95·0.05/100) ≈ 2.2 points, so values from
about 91% to 99% are consistent with a correct method. The band is a little stricter above 95%,
because over-coverage means intervals that are needlessly wide.

### 4. What can go wrong (and what guards against it)

- **Contract drift.** If the backend changes a model and the types are not regenerated, the UI
  breaks at runtime. Guard: types are generated, the mocks are the contract's own examples, and
  the backend's contract test checks that the generated files are current.
- **Input types are stricter than the API.** The generated Input types mark fields with defaults
  as required (an openapi-typescript default). The client states which fields the server fills
  in (`Defaulted<WhatIfRequest, 'days' | 'n_draws'>`) instead of hiding the problem with `any`.
- **Stale results.** After re-running drivers, old what-if answers are wrong. Guard: the drivers
  job's completion invalidates every scenario query.
- **Request races while dragging.** Debouncing plus keying the cache by the request body means a
  late answer can only fill the cache entry of the request that produced it.
- **Polling forever.** A job that never reaches a final state would poll forever; the interval
  stops at succeeded/failed/cancelled, and Cancel is always offered.
- **Time zones.** "2025-12-31" parsed as local time can become 30 December in some zones. All
  dates are parsed and formatted as UTC calendar days.
- **Colour.** Mid-tone heatmap cells give about 4:1 contrast for either white or ink text, just
  under the 4.5:1 text target. The table view is the accessible fallback.
- **Test-environment quirks.** Under Vitest, jsdom's FormData cannot be sent by Node's fetch, so
  the upload test stubs only the multipart call; every other step uses the real client and mocks.

### 5. What real data changed

The screens were built on mock answers. Mocks are shaped like the developer's expectations: short
labels, round prices, few warnings. Then the app ran on the real models, on a 200-product
simulated market, the real FreshRetailNet sample and a messy CSV upload. Things broke that no mock
had shown. In game terms: the UI was tested with placeholder save files, and real saves are
bigger and stranger.

- **Money is not always lari.** The sample has no real prices, only price ratios (list price = 1).
  Every price axis tick read "₾1". Now the open dataset sets the money unit: lari, or plain
  "list-price units" for the sample. Amounts below 100 keep cents (₾13.38, not ₾13), and an axis
  gets just enough decimals that no two ticks print the same.
- **Rounding can print "-0.000".** A tiny negative number rounds to a negative zero. The number
  formatter now never shows the minus sign on a zero.
- **Notes are not problems.** The sample arrives with nine long notes about where it came from.
  Stacked above every page, they pushed the content off the screen. Now only missing inputs ("No
  cost data") stay at the top; the notes fold into one line ("9 notes about this data") and are
  listed in full on the Overview.
- **Codes need words.** The backend sends codes such as `at_guardrail` or `baseline_stock_zero`.
  One table (`lib/notices.ts`) turns each into a short label and a severity: grey for a note,
  amber for a warning. A code the table does not know still shows, as words.
- **Long labels and long lists.** Four rows read "Rivals' discount depth last week: Rival…", so
  you could not tell them apart. Labels now wrap onto two balanced lines. LightGBM listed 26
  features, 17 of them holidays at about 0%: the chart now shows the top nine and one grey row for
  the rest. Validation compared 31 parameters on one axis; it now shows one kind at a time
  (elasticities, competitor price, events, stock), each on its own scale.
- **A missing input needs a way in.** The sample has no unit costs, and the server answered "Enter
  the unit cost", but there was no field to type it in. Best price and What-if now have a cost
  field, and What-if has a stock field, with the unit spelled out.
- **One scale for very different numbers.** A sales change of +45% next to a profit change of
  -78% turned the change markers into specks. Each change is now a bar from zero with its
  interval.
- **Real waits are long.** Validation takes about 40 seconds, and a live AI explanation takes many
  seconds too. The jobs menu used to hear about a job only when it finished; now it hears when it
  starts. The AI panel counts the seconds while Claude writes, and shows its answer as paragraphs
  (Claude's four paragraphs used to run together into one block).
- **Say "no data" before the user clicks.** With no competitor prices, the competitor page used to
  offer a Run button for an analysis that could not work. Now it reads the dataset's capabilities
  and explains at once.

The lesson: run the real thing early. Mock data tests the code paths you thought of; real data
finds the ones you did not.

### 6. Being told, not guessing: money units and the flat top of profit

The first fix for "money is not always lari" was a guess: the UI treated a dataset as list-price
units when its `source` was `"sample"`. A guess like that breaks as soon as a new case appears,
for example a shop that uploads prices in dollars. In game terms: the client should not work out
a player's region from their name; the server should send the region.

So the backend now says it, in two contract fields on every dataset:

- `price_unit`: `"currency"` (money) or `"share_of_list_price"` (ratios, list price = 1);
- `currency`: an ISO code such as `"GEL"`, or `null` when nobody said.

The dataset layout turns these into one `Money` object (format, compact, signed, axis ticks) and
puts it in a React context; any component calls `useMoney()`. GEL, USD, EUR and GBP print their
sign first (₾1,139, $1,139); any other code goes after the number (1,139 AMD); an unknown
currency prints no sign; list-price shares print plain numbers (0.88). There is one cached object
per unit, so a chart receives the same formatter every render and does not redraw for nothing.
A CSV of numbers does not say what the numbers are, so the upload form now asks (GEL by default).

The Best price page learned three things from the same contract change:

- **The top of the profit curve is flat.** Near the best price, profit hardly changes, like the
  top of a jump arc. The backend sends every price whose profit is within 1% of the best. The
  chart shades that range green, and one sentence says it: "Any price from ₾914 to ₾997 earns
  within 1% of the best profit." When the range is wide (20% of the price or more), the sentence
  says the exact price matters little. That matters most when elasticity is near -1, where the
  "best" price itself is very uncertain but the profit at stake is small.
- **A percentage of zero is not a number.** If today's price equals the unit cost, today's profit
  is 0 and "+X%" would divide by zero. The backend sends `null` for the percentage and always
  sends the gain as an amount (`profit_gain`); the page shows the amount and says why there is no
  percentage.
- **An assumption you can see.** The real sample has no unit costs, so the category table used
  to show nothing. Now it has "Assume unit cost = 60% of list price", and every row whose cost
  was assumed is marked (a badge with a tooltip, or one note when every row is assumed). The
  numbers still appear, but the user can see which ones rest on a guess and change it.

Two small readability fixes came with it: axes in percentage points read "+20 pp" instead of
"+20.0", and on the Data page the top bar names the last opened dataset (the one the menu links
lead to) instead of a puzzling "No dataset selected".

### How to explain this in an interview

- "The frontend is typed from the backend's own models: a field rename breaks the build, not the
  user. Every endpoint has a mock answer taken from the same example files the backend tests, so
  I could build all nine screens before the models existed, and switch to the real API with no
  code change."
- "Slow work runs as jobs. The UI polls once a second, shows progress, can cancel, and when a job
  finishes it invalidates exactly the cached results that depend on it. It is a small state
  machine, like a match lobby polling the server for a ready state."
- "I never show a number without its interval. A forest plot shows each model's estimate with
  its 95% whisker, and on simulated data the true value as a diamond, so you can see the naive
  models miss and the corrected ones cover the truth. The Monte Carlo page measures that coverage
  over 100 markets, the same way I verify a game's RTP over millions of rounds."
- "Lifts are shown as 100·(exp(b) - 1) with the interval ends transformed the same way, which is
  valid because exp is monotone. What-if changes come from paired bootstrap draws, which is why the
  change interval is tighter than the two outcome intervals look."
- "The best price has a closed form for constant elasticity, p* = c·ε/(1+ε), which only exists for
  ε < -1. The page shows it next to the numerical optimum as a sanity check, and greys out prices
  the data never saw."
- "Accessibility and honesty are design rules, not extras: every chart has a table view, status
  is icon plus word, simulated data is always labelled, and the palette was validated with a
  colour-blindness script rather than by eye."
