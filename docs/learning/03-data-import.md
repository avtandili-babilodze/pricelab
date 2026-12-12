## Part 3: data import, the real sample, and the overview

### What was built

1. **Upload and import** (`backend/pricelab/ingest/`). A retailer uploads CSV or Excel files
   (one per table: sales, competitor prices, products, calendar). The app reads them, guesses
   which column is which, cleans the data, and shows a **validation report** before anything is
   saved. Then it builds a `Dataset`, the in-memory object every model takes.
2. **A real sample** (`data/sample/freshretailnet_300.parquet`). 300 real store-product series
   from the public FreshRetailNet-50K dataset, adapted to our schema, so every model can be shown
   working on real data and not only on simulated data.
3. **The overview** (`backend/pricelab/overview/`). Headline numbers (KPIs), per-category and
   per-product statistics, and one product's price and sales history for the Overview page.

Think of the importer as a game engine's **asset import pipeline**. You drop a texture into
Unity; the engine detects the format, converts it, checks it (not a power of two? too big?),
applies fixes, and prints warnings in the console. Nothing reaches the game until the import
succeeded. Here the "assets" are sales tables, and the warnings are the validation report.

### The pipeline

```
upload ─▶ read raw cells ─▶ guess mapping ─▶ (user edits mapping)
       ─▶ parse types ─▶ clean each table ─▶ check time structure ─▶ report ─▶ Dataset
```

Each step is one module: `files.py` (save and read), `mapping.py` (guess), `parsing.py` (types),
`cleaning.py` (rules and fixes), `timeline.py` (frequency, gaps), `importer.py` (glue). The
report the user approves (`validate_import`) and the dataset that gets built (`build_dataset`)
come from **the same function** (`prepare_import`), so the report describes exactly the fixes the
dataset will contain. There is no second code path that could disagree.

### Reading files: the boring part that breaks everything

Real exports are messy, so the reader keeps every cell *raw* and lets the parsers decide later:

- **Encoding.** Text is tried as UTF-8 (with or without the byte-order mark), then cp1251
  (Cyrillic Windows, common in exports from Russian-language accounting software in Georgia),
  then latin-1. Latin-1 accepts every byte, so it never fails, but a file in yet another code
  page decodes with wrong letters. The preview shows the first 20 rows, so the user sees that.
- **Delimiter sniffing.** Each candidate (`,` `;` tab `|`) splits the first 50 lines, respecting
  quotes. The winner is the one whose lines most often have the same number of fields (and, on
  a tie, more fields). `"Blender, 1.5 L";"1 299,50"` splits correctly on `;`.
- **Title lines.** Exports often begin with "Sales report 2024" and a blank line. The header is
  the first row with at least two filled cells.
- **Excel.** XLSX is read with openpyxl, old XLS with xlrd directly (column by column; Excel
  stores dates as day numbers from 1899-12-30). With several sheets and no choice made, the app
  reads the sheet whose columns best match the table (the sum of the mapping confidences of the
  required columns, scored on the first 50 rows), so a "Notes" sheet in front does not win.
- **Safety.** Uploads get a random id (`up` + 10 hex digits) that is checked against a strict
  pattern before use, so a crafted id cannot point outside the upload folder. File names are
  sanitised (no folders, no `CON.csv`), and files above 100 MB are refused.

### Parsing numbers and dates

**Numbers.** `"1 299,50"`, `"1.299,50"`, `"1,299.50"`, `"₾ 3,00"`, `"(5.00)"` are all
numbers. The parser decides *per column* whether the decimal mark is `,` or `.` by voting with
the unambiguous values only: `12,5` or `1.299,50` vote for a decimal comma; `12.5` or `1,299.50`
vote for a decimal point. `1,299` alone is ambiguous (one thousand two hundred ninety-nine, or
one point two nine nine) and is read with a decimal point, the more common reading for prices.

**Dates and the day-first problem.** `03/04/2024` is 3 April in Georgia and 4 March in the US.
If any day number is above 12 the order is obvious. If *every* day is 12 or less, both readings
are valid, and the parser uses a neat trick: real sales data is regular. Sort the distinct dates
of each reading and measure

```
regularity = (number of steps equal to the most common step) / (number of steps)
```

Twelve consecutive days written month-first (`01/01` ... `01/12`) read month-first give steps
of 1 day every time: regularity 1. Read day-first, they become 1 January, 1 February, ...,
1 December: steps of 29 to 31 days, regularity 6/11 ≈ 0.55. The more regular reading wins and the
report says so (info). If both are equally regular (for example a single date), day-first wins
by default and the report raises a **warning**, because that is a guess.

**Speed trick.** A two-year daily table has 146,000 rows but only 730 distinct dates, so every
parser works on the distinct values and maps the answers back. The slow per-value work is
proportional to 730, not to 146,000.

**Flags with polarity.** `yes/no`, `1/0`, `true/false` keep their truth value. Stock phrases
depend on the target column: "out of stock" is `True` for our `stockout` flag and `False` for a
competitor's `in_stock` flag.

### Guessing the column mapping

For every pair (our column, uploaded column) the guesser computes a score in [0, 1].

**Name evidence** `n` (after normalising: lower case, accents removed, `SalePrice` split into
`sale_price`):

| Rule | Score |
|---|---|
| exact name (`price`) | 1.00 |
| a known synonym (`sale_price`, `sku`, Georgian `ფასი`, Russian `цена`) | 0.90 |
| every word of a synonym appears in the name (`unit_price_gel`) | 0.60 + 0.20 × (synonym words / name words) |
| typo-level similarity r ≥ 0.75 (`prise`) | 0.75 × r |

**Content evidence** `c`: the share of the first 500 values that parse as the target's kind
(dates, numbers, yes/no). The score is

```
score = n × (0.4 + 0.6 × c)
```

so a column called "Stock" that holds `yes`/`no` cannot become the stock *level* (c = 0 gives
0.4 × 0.9 = 0.36, below the 0.45 threshold). **Content-only hints** catch columns with no useful
name: a column full of dates is a likely `date` (0.6).

Two safety rules came from bugs the tests found:

- **No fuzzy matching for yes/no flags.** "stock" and "stockout" are 77% similar as strings and
  opposite in meaning. A `Stock: yes` column means *in* stock; mapped to `stockout` it would flip
  every censoring flag.
- **One-to-one.** No uploaded column may feed two targets. The final choice is a *maximum-weight
  bipartite matching* (the Hungarian algorithm, `scipy.optimize.linear_sum_assignment`): it picks
  the set of pairs with the largest total score such that every column is used at most once. A
  greedy "best pair first" could give "Old Price" to `price` and leave `original_price` empty;
  the matching sees that the total is higher the other way round.

### The validation rules and why each one matters statistically

**Severity policy.** *Error* only when the data cannot be used (a required column unmapped or
completely unreadable, no sales table, fewer than two dates). *Warning* when something is wrong
or suspicious: the message says which automatic fix was applied, or, when no safe fix exists
(gaps, a suspicious unit), that nothing was changed and what to do. *Info* for facts that change
nothing (short histories, ambiguous dates resolved reliably).

**How messages read.** Every message is built with the small helpers in `pricelab/text.py`, so
they read like normal English: "1 row has no price; it is dropped" but "3 rows have no price;
they are dropped", "1,993 product-days" (with a thousands separator), dates as "10 Jan 2025"
(not "2025-01-10"), and lists as "columns 'a' and 'b'" (not "column(s) a, b"). The example rows
under a message use the same style: "6 Jan 2025 / TV-55 / 3".

| Rule | Automatic fix | Why it matters |
|---|---|---|
| missing required value | row dropped | a row without a price or a date cannot enter any model |
| unreadable value (`abc` in price) | treated as missing | same; the report shows examples so a wrong mapping is obvious |
| negative units | row dropped | count models need y ≥ 0; netted returns are not demand |
| price ≤ 0 | row dropped | log(price) is undefined |
| price > original price | original raised to the price | discount depth 1 − p/o would be negative |
| exact duplicate rows | copies dropped | duplicates double-count sales (below) |
| different rows for one (date, product) | combined: units summed, price weighted by units | one row per store or per sale must become one row per period |
| closing stock mapped as opening stock | converted: opening = closing + sold | the stockout flag is the censoring indicator of model M2 |
| dates missing for every product | reported, not filled | shop closed or export broken |
| dates missing inside one product's range | reported, not filled | lags skip the gap; omitted zero days bias demand (below) |
| product with < 30 days (< 12 weeks) | none (info) | its estimates lean on its category |
| competitor rows for products we do not sell | dropped | they cannot enter a model of our sales |
| weekly rows in daily data | reported | weekly totals look like one huge day |
| units vary less than counts can (variance/mean < 0.7) | reported, not changed | units in kg or packs break the count models (see the real sample below) |

**Duplicates double-count.** Suppose the true daily sales are `y_1 ... y_n` and some rows appear
twice. The sample mean becomes a weighted mean `Σ w_t y_t / Σ w_t` with weights 1 or 2. If the
duplicated days are not random (an export that repeats promotion days, say), the mean and the
price effect are biased. Even when they *are* random, the regression thinks it has more
independent observations than it does, so **standard errors shrink by about 1/√2 for the
duplicated part and the 95% intervals become too narrow**: the coverage tests of the validation
page would fail. Game analogy: a damage event that fires twice per hit. The total looks right
only by accident, and your DPS statistics are wrong.

**When duplicates are not duplicates.** If more than half of the rows share their (date,
product) with another row, the file is at a finer grain: one row per store, or one row per sale.
Then two identical rows can be two genuine identical sales, so nothing is dropped and everything
is summed. Prices are combined as `Σ p·u / Σ u` (and the list price with the same weights), which
keeps `price ≤ original_price` and keeps revenue `Σ p·u` exactly.

**price > original breaks the discount depth.** Depth is `d = 1 − p/o`. With `p > o` it is
negative, which no discount feature can mean. Raising `o` to `p` makes the row "not discounted",
the only safe reading. If most rows whose two prices differ have `p > o`, the report adds "are
the columns swapped?". A tiny excess (at most 0.01%) is rounding (prices rounded to cents, list
prices not) and is clipped silently.

**Gaps break lags.** Many features look backwards: yesterday's price, the last 7 days' sales.
Computed as "the previous row", they silently become "the previous *available* row" across a gap.
Worse is the most common cause of gaps: **exports that leave out days with zero sales**. Then we
only see `Y` when `Y > 0`. For Poisson demand with mean λ,

```
E[Y | Y > 0] = λ / (1 − e^(−λ))
```

For a slow seller with λ = 0.5 per day that is 1.27: demand looks 2.5 times higher than it is.
It also flattens the price response. The observed elasticity is the true one multiplied by

```
d log E[Y | Y > 0] / d log λ = 1 − λ e^(−λ) / (1 − e^(−λ))
```

which is 0.23 at λ = 0.5: a true elasticity of −2 would look like −0.46. That is why the gap
message tells the user to add zero-sales days with `units_sold = 0`. The importer cannot do it
itself, because it cannot know whether a missing day sold zero or was not recorded.

**Opening vs closing stock.** Our schema's `stock_on_hand` is the stock at the *start* of the
period, so `units_sold ≤ stock_on_hand` must hold, and a period is a stockout when
`units_sold ≥ stock_on_hand` (everything that was there got sold). If more than 20% of rows
break `units_sold ≤ stock`, the column is almost certainly closing stock, and it is converted.
Getting this wrong would make the stockout flag fire on random days, and the censoring
correction would add noise instead of removing bias.

### Frequency detection

For every product, sort its distinct dates and take the steps between neighbours (in days). Pool
all steps; the **mode** decides: 1 → daily, 7 → weekly, anything else → irregular. The mode is
robust to gaps: a daily series with missing days still has step 1 far more often than any other
step. A product whose steps are all multiples of 7 inside daily data is flagged as "mixed
frequency".

### Graceful degradation

Missing optional inputs switch features off, and the app says so in plain sentences:

| Missing | What happens |
|---|---|
| competitor prices | competitor terms are dropped from the models |
| stock (levels or stockout flags) | the stockout correction (M2) is skipped; sold-out days count as full demand |
| cost | profit and best price need a unit cost entered by hand |
| original price | discounts cannot be told apart from price changes |
| products table | every product is in category "all" |
| calendar | the built-in Georgian calendar is used |

The `capabilities` object (has competitors / stock / cost / events / truth) is what the other
parts of the app read to decide what to run.

### The real sample: FreshRetailNet-50K

**Licence first.** The dataset card on Hugging Face says **CC BY 4.0**: sharing and adapting are
allowed, including commercially, with credit, a link to the licence and a note of the changes.
So a small extract is committed, with `data/sample/README.md` giving the source, licence,
citation, the exact dataset revision and SHA-256, and the selection rule. The download is
106 MB (well under the project's 500 MB limit); `scripts/download_sample.py` rebuilds the
identical extract (a slow test checks that the rebuilt table equals the committed one).

**Checked on the data, not guessed:**

- `discount` is a **price ratio**: the card says "1.0 means no discount, 0.9 means 10% off".
  There are no absolute prices at all. About 0.4% of rows have 0, concentrated in a few hundred
  series with *high* sales, so 0 means "missing", not "free".
- `hours_stock_status` has 24 hourly flags with **1 = out of stock**: summing hours 6 to 21
  reproduces `stock_hour6_22_cnt` on every row checked, and hourly sales in flagged hours are
  about 10 times lower.
- `sale_amount` is "normalised (multiplied by a specific coefficient)": not whole units. It is
  recorded in steps of 0.1 (98% of values are whole multiples of 0.1).
- `holiday_flag` is one value per date and marks **every weekend** plus the public holidays
  (Qingming 4 to 6 April, Labour Day 1 to 5 May, Dragon Boat 8 to 10 June 2024).
- `activity_flag` (promotion) coincides with a discount on 98% of promotion days.

**The adapter:**

| Our column | From |
|---|---|
| `product_id` | `S<store>-P<product>`: one store-product series is one product |
| `units_sold` | 10 × `sale_amount` (why: next paragraphs) |
| `original_price` | 1.0 (a normalised list price) |
| `price` | `discount` (the ratio); `log(price) = log(discount)` |
| `stockout` | at least one out-of-stock hour between 6:00 and 22:00 |
| `category` | `first_category_id` |
| calendar | runs of `holiday_flag` days that contain a weekday |

Because these prices are shares of the list price, the dataset is saved with
`price_unit = "share_of_list_price"` and no currency. The app then writes a price as "0.80 of
the list price" (20% off) instead of a money amount; simulated data is in lari (GEL), and an
upload uses the currency chosen at import.

**Why a constant scale does not hurt elasticities.** With a log link,
`log E[c·Y] = log c + log λ`: the unknown constant `c` is absorbed by the product fixed effects,
and every slope (elasticity, holiday lift) is unchanged.

**But the scale broke the count model, and the fix is ×10.** The first end-to-end run on the
sample failed: the naive model M0 fitted, but the negative-binomial models M1 and M2 "did not
converge after 200 iterations". The reason is a property of counts. For any count variable,
`Var(Y) ≥ E(Y)` in practice (Poisson has equality; the negative binomial has
`Var = μ + μ²/θ ≥ μ`). Scaling by a constant changes the ratio linearly:

```
Var(cY) / E(cY) = c · Var(Y) / E(Y)
```

In the published scale the median variance/mean ratio per series is **0.21**, and 97% of series
are below 1: the data vary *less* than any count can. The negative binomial then wants θ → ∞
(no extra variance at all, and still too much), θ runs into its bound and Newton's method
crawls. Multiplying by 10, the recording step, makes 98% of the values whole numbers and gives a
median ratio of **2.1**, typical of retail counts (and consistent with the publisher's constant
being about 1/10). After that, M0, M1, M2 and M3 all fit in half a second. The elasticities and
lifts are the same as they would be in any scale; only the *levels* (units, revenue) are in
"tenths of a normalised unit". Lesson: a model's assumptions can be broken by something as
innocent as the unit of measurement, and "it did not converge" is a symptom to investigate,
not to retry.

**The sample end to end** (after the fix; real data, so there is no truth to compare with):

| Analysis | Result |
|---|---|
| Drivers | M0 (naive): elasticity −0.86. M1: per-category −0.75 to −2.79. M2 (stockout-corrected): −1.00 to −3.49, larger in magnitude than M1, as censoring theory predicts. M3 fits. M4 is skipped: no cost, so no instrument. Labour Day lift +9% (95% CI +4% to +14%) in M2 |
| What-if, Best price | run (with a unit cost entered by hand, e.g. 0.6 of the list price) |
| Accuracy | with a 4-week test window (90 days is too short for the default 8 weeks, so the app shortens it automatically and says so): WAPE 0.48 seasonal naive, 0.53 GLM (M2), 0.40 LightGBM. The GLM over-forecasts sales (bias +0.32) because M2 predicts *demand*, and on 47% stockout days sales are below demand |

**Stockouts are censoring.** On a day with out-of-stock hours we saw fewer sales than the demand,
so `y` is a lower bound and model M2 uses `P(D ≥ y)` instead of `P(D = y)`. In this sample that
is **47% of product-days**, a lot: unbiased but less precise. A finer model could use the share
of in-stock hours as exposure; the schema has no slot for it, so that is a stated limit.

**Why not put weekends in the calendar.** If the holiday indicator `h_t` is 1 on every Saturday
and Sunday, then `h ≈ d_Sat + d_Sun`, where `d_Sat` and `d_Sun` are the day-of-week dummies every
model already has. That is (almost) perfect collinearity: the holiday coefficient would be
identified only from the handful of weekday holidays, with a huge variance, and it would steal
the weekend effect. So only runs that contain a weekday become events, named from the 2024
Chinese holiday schedule. The Georgian calendar is not used for this data.

**Omitted promotions.** The promotion flag has no column in our schema. Because promotions and
discounts move together, the omitted-variable formula

```
plim β̂_discount = β_discount + β_promotion × Cov(discount, promotion) / Var(discount)
```

says the estimated price effect also contains the promotion's lift (banners, placement). The
notes say the price sensitivity is probably overstated.

**The selection.** The extract takes the 6 largest product categories and draws 50 series from
each (seed 20250508) among series with all 90 days, a valid price every day and at least two
different prices. The last condition is a deliberate selection: a product whose price never
moves carries no information about its own price response (its fixed effect absorbs everything),
so the estimand is "the price response of products whose price varies". It is written down
in the README and in the dataset notes.

**Honesty.** The first note of the dataset says: real fresh-grocery data from China, not Georgian
electronics; it shows the method on real data and says nothing about electronics prices.

### The overview statistics

One row of `own_sales` is one product-period. With depth `d = 1 − price/original`:

- **discounted** means `d ≥ 0.5%` (so rounding noise is not a discount);
- **discount frequency** = share of product-periods discounted;
- **mean discount depth** = mean of `d` over the discounted periods only;
- **stockout rate** = share of product-periods flagged (none without stock data);
- **gap to the cheapest competitor** = mean of `log(our price / cheapest in-stock competitor
  price)`, using the shared definition in `models/demand.py`; positive means we are dearer.

Every figure is a vectorised group-by. Two speed lessons: iterating over a pandas string column
in Python (`set(column)`) cost 0.25 s on 146,000 rows, while `column.unique()` costs
milliseconds; and the quality report, KPIs and product table are cached per in-memory dataset
(datasets never change once built). On a simulator-sized dataset (146,000 sales rows, 584,000
competitor rows) the summary takes about 15 ms, the first overview about 0.45 s and repeat views
about 15 ms; one product's history takes about 65 ms.

### What can go wrong

- **A wrong guess the user does not check.** The mapping shows confidences; anything below 0.9 is
  worth a look. Validation then catches most wrong mappings (letters in a price column).
- **Zero-sales days missing from the export.** The single most damaging problem (see above), and
  it cannot be fixed automatically, only flagged as gaps.
- **A file in an unexpected code page** decodes as latin-1 with wrong letters. The preview shows it.
- **Day-first by default.** When every date is ambiguous *and* irregular, the guess may be wrong;
  it is reported as a warning.
- **The unit of sales.** Sales in kg, packs or thousands vary less than item counts can, and the
  negative-binomial models then fail to converge (exactly what happened with the real sample
  before the ×10 fix). The importer warns but cannot know the right factor.
- **Combining rows assumes a finer grain.** Two conflicting rows for one product-day are summed;
  if they were really a correction of a mistake, the sum is wrong. The warning says what was
  done.
- **The real sample is not electronics.** Fresh groceries have short shelf lives, daily
  restocking and promotions tied to discounts; elasticities from it say nothing about TVs.

### How to explain this in an interview

- **"What happens when I upload a file?"** "It is read raw, the columns are matched to the schema
  by a score that combines name similarity and content, the user confirms, and then every row
  goes through explicit rules. Each rule either blocks the import (error) or applies a stated fix
  (warning). The report and the dataset come from the same code, so what you approve is what you
  get."
- **"Why does a duplicate row matter so much?"** "It double-counts sales, which biases the level,
  and it makes the model think it has more independent data than it has, so the standard errors
  are too small and the 95% intervals stop covering the truth 95% of the time."
- **"What is the worst data problem you guard against?"** "Exports that drop zero-sales days. We
  then only see E[Y | Y > 0] = λ/(1 − e^−λ). For a slow seller that inflates demand 2.5 times and
  shrinks the elasticity to a quarter of its true value. I can't fix it automatically, so the gap
  warning explains it."
- **"How do you know 03/04 is April?"** "If any day is above 12 it is obvious. If not, I parse
  both ways and keep the reading whose dates form the more regular sequence, because sales data
  is daily or weekly. If that is a tie, I use day-first and warn."
- **"Why FreshRetailNet?"** "It is real, its licence (CC BY 4.0) allows redistribution, and it
  has hourly stockout flags, which is exactly what the censoring model needs. I checked the
  column meanings on the data: the discount is a price ratio, 1 means out of stock. I also say
  clearly that it is Chinese grocery data, not Georgian electronics, and that its promotion flag
  is missing from our schema, so its price effect is probably overstated."
- **"A model did not converge on real data. What did you do?"** "I treated it as a symptom. The
  sales were published in a scaled unit, and in that scale the variance was below the mean,
  which no count distribution allows: Var(cY)/E(cY) = c·Var(Y)/E(Y). Multiplying by 10, the
  recording step, gave whole numbers and a variance/mean ratio of 2, and all models fitted.
  Elasticities don't depend on that constant under a log link, so the fix changes nothing that
  is interpreted. I also added an import warning for the same situation in uploaded data."
- **"How is this like your game work?"** "It is an asset import pipeline with validation: detect
  the format, convert, check invariants, log warnings with the fix applied, and never let a bad
  asset into the build silently."
