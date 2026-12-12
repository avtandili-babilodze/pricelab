# PriceLab

PriceLab is a local web app that measures how a retailer's own price, discounts, competitors'
prices and stockouts, holidays and own stock drive sales. It answers "what happens if I change
my price?", recommends a profit-maximising price, and works in reverse to forecast when
competitors will discount. Every number comes with an uncertainty range. The app includes a
market simulator in which the true effects are known, so it can show that its own models recover
them: the same idea as checking a game's payout maths with millions of simulated rounds. It also
runs on real data, uploaded as CSV or Excel, and ships with a small real sample.

![Best price: profit curve with its 95% band, the recommended price and its range](docs/screenshots/07-best-price.png)

## Contents

- [What each screen answers](#what-each-screen-answers)
- [Quick start](#quick-start)
- [AI explanations (optional)](#ai-explanations-optional)
- [Data sources](#data-sources)
- [Headline results](#headline-results)
- [Project structure](#project-structure)
- [Development](#development)
- [Documentation](#documentation)
- [Limitations](#limitations)
- [Licence](#licence)

## What each screen answers

| Screen | Question | Screenshot |
|---|---|---|
| Data | Where does the data come from? Simulate a market, upload files, or load the real sample. | [simulate](docs/screenshots/01-data-simulate.png), [upload](docs/screenshots/02-data-upload.png), [sample](docs/screenshots/03-data-sample.png) |
| Overview | What is in this data? Price history against competitors, discount periods, stockouts, holidays, data quality. | [04](docs/screenshots/04-overview.png) |
| Drivers | What moves sales? Elasticities per category, holiday lifts, competitor and stock effects, each with a 95% interval; naive against corrected models. | [05](docs/screenshots/05-drivers.png) |
| What-if | What happens if I change the price (or the discount, competitor price, stock, events)? Outcome with an interval, against "no change". | [06](docs/screenshots/06-what-if.png) |
| Best price | Which price earns the most? Recommendation with its range, profit curve with a band, a table per category, guardrail warnings. | [07](docs/screenshots/07-best-price.png) |
| Competitor forecast | When will competitors discount? Probability per competitor, category and week, expected depth, backtest scores. | [08](docs/screenshots/08-competitor-forecast.png) |
| Accuracy | How accurate are the forecasts? Seasonal naive, the regression model and LightGBM on held-out weeks, with interval coverage. | [09](docs/screenshots/09-accuracy.png) |
| Validation | Does the method find the truth? Truth against estimate, and a Monte Carlo study of bias and coverage. Simulated data only. | [10](docs/screenshots/10-validation.png) |
| Export | What goes into the workbook? One Excel file with a sheet per analysis. | [11](docs/screenshots/11-export.png) |

An **Explain with AI** button on Drivers, Best price, Competitor forecast and Accuracy writes a
short plain-language reading of the page, in English or Georgian
([screenshot](docs/screenshots/12-explain-with-ai-georgian.png)). Slow analyses run as
background jobs with progress and cancel ([13](docs/screenshots/13-job-running.png)); screens
say plainly when an analysis has not run yet ([14](docs/screenshots/14-analysis-not-run.png)) or
when an input is missing ([15](docs/screenshots/15-no-competitor-data.png)). On the real sample:
[overview](docs/screenshots/16-sample-overview.png),
[best price with a hand-entered cost](docs/screenshots/19-sample-best-price.png),
[accuracy with a shortened test window](docs/screenshots/20-sample-accuracy.png) and
[what-if](docs/screenshots/21-sample-what-if.png); also the
[category table](docs/screenshots/17-best-price-table.png), the
[upload validation report](docs/screenshots/18-upload-validation-report.png) and the
[jobs menu](docs/screenshots/22-jobs-menu.png).

## Quick start

- **Windows:** double-click `start.bat`, or run it from a terminal.
- **macOS / Linux** (or Git Bash on Windows): `./start.sh`.

The script:

1. creates a Python 3.12 virtual environment in `.venv` if it is missing (and replaces one that
   is not a working 3.12 environment);
2. installs the pinned Python packages from `backend/requirements.txt` (again only when that
   file changes);
3. builds the frontend if `frontend/dist` does not exist (`npm ci` when the lock file changed,
   then `npm run build`);
4. starts the server and opens <http://localhost:8000>.

The first run downloads packages and takes a few minutes; later runs skip the steps that are
already done. Pass
`--rebuild` (`start.bat --rebuild`, `./start.sh --rebuild`) to force a fresh frontend build,
for example after pulling changes. Set `PRICELAB_PORT` to serve on another port than 8000.
Stop the server with Ctrl+C.

Then pick a data source on the Data screen and run Drivers. Everything else builds on it.

### Requirements

- **Python 3.12** (the backend requires 3.12.x). If the script finds none, it says how to install
  it: `brew install python@3.12` on macOS, `sudo apt install python3.12 python3.12-venv` on
  Ubuntu/Debian, or a Python installer / `winget install Python.Python.3.12` on Windows. On
  macOS/Linux with [uv](https://docs.astral.sh/uv/) installed, `start.sh` fetches Python 3.12
  itself.
- **Node.js 20.19+ or 22.12+** with npm, only to build the frontend (Vite 8's requirement).
- Internet only for the first install and for the optional AI explanations. All data and
  results stay on your machine, under `data/cache/` (git-ignored).

Developed on Windows 11. `start.sh` and the backend test suite were also run on Ubuntu 26.04
(under WSL), which ships only Python 3.14; `start.sh` used uv to get 3.12 there. macOS is not
tested.

## AI explanations (optional)

The AI never computes a number. The backend sends Claude a compact, numbers-only summary of one
page's results (estimates with intervals, metrics; never raw data), with fixed rules: use only
these numbers, mention the uncertainty, do not invent causes, say when the data is simulated.
It returns about 180 to 200 words (at most 230; Georgian replies are shorter in words).

**Credentials**, either of:

- `ant auth login` (browser sign-in, no key to copy), or
- `ANTHROPIC_API_KEY=...` in a `.env` file in the repository root. `.env` is git-ignored, and the
  key never reaches the browser, the logs or the cache.

**Settings** (environment variables, or the same lines in `.env`):

| Variable | Default | Meaning |
|---|---|---|
| `PRICELAB_AI_MODEL` | `claude-opus-5-5` | Claude model, for example `claude-haiku-5-5` for a cheaper one |
| `PRICELAB_AI_CAP_USD` | `1.0` | Hard spending cap per server session, in US dollars |

**Cost.** Measured with `claude-opus-5-5` on the Drivers page: **$0.039** for an English
explanation (3,962 input and 1,071 output tokens, 216 words) and **$0.034** for a Georgian one
(158 words); output includes billed thinking. The estimate the panel shows before you
click is a conservative upper bound (about $0.10), which is what lets the session cap be a hard
guarantee. Repeat clicks on unchanged results are served from a cache (also after a restart)
for **$0**.

**Without credentials** the button is disabled and says why. Everything else works the same.

## Data sources

**Simulated market.** A configurable electronics market: 1 own shop and 4 competitors (leaders
that discount ahead of events, followers that copy them), about 200 products in 6 categories,
two years of daily data, stockouts from an (s, S) stock policy, holiday and event effects,
prices that react to demand shocks, supplier-cost shocks. Every true parameter is stored with
the data. Simulated results are labelled "Simulated data" on every screen. They prove the
method, not facts about any real market.

**Real sample.** A 300-series, 90-day extract of
[FreshRetailNet-50K](https://huggingface.co/datasets/Dingdong-Inc/FreshRetailNet-50K) by
Dingdong-Inc, licensed [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) and committed in
[`data/sample/`](data/sample/README.md) with full attribution and the list of changes. It is
**fresh-grocery data from China, not electronics**. It has hourly stockout flags (which the
censoring model uses) but no competitor prices and no unit costs, so it shows the app's
"no competitor data" mode, and Best price asks for a unit cost (the category table can assume one
as a share of the list price). Its prices are published as shares of the list price (0.80 = 20%
off), and the app shows them that way instead of as lari.

**Upload.** CSV, TSV or TXT (common encodings and delimiters are detected), XLSX/XLSM and XLS,
up to 100 MB per file. The app guesses the column mapping (names in English, Georgian or
Russian, plus the content of each column), lets you edit it, and shows a validation report
before anything is saved.

| Table | Required columns | Optional columns |
|---|---|---|
| `own_sales` (required) | `date`, `product_id`, `units_sold`, `price` | `original_price`, `stock_on_hand`, `cost`, `stockout` |
| `competitor_prices` | `date`, `competitor`, `product_id`, `price` | `original_price`, `in_stock` |
| `products` | `product_id` | `category`, `brand`, `name`, `unit_cost` |
| `calendar` | `date`, `event` | `kind` |

Daily or weekly data. Missing tables degrade gracefully: without competitor prices the
competitor terms are dropped, without stock the stockout correction is skipped, without a
calendar the built-in Georgian retail calendar is used, and the screens say so.

## Headline results

**The models recover the truth on simulated markets.** 100 markets per scenario, each 60
products × 365 days, every model refitted on each. Mean over the six category elasticities
([full results](docs/METHODS.md#73-results)):

| Scenario | Model | Mean abs. relative bias | Mean 95% coverage |
|---|---|---|---|
| Stockouts hide demand | M1 (GLM, sales read as demand) | 13.6% | 69.7% |
| Stockouts hide demand | M2 (censored likelihood) | 1.2% | 92.3% |
| Price reacts to demand | M2 | 20.3% | 49.8% |
| Price reacts to demand | M4 (cost instrument) | 0.9% | 94.5% |
| Both at once | M0 (naive) | 79.5% | 0.0% |
| Both at once | M4 | 1.5% | 95.8% |

All 15 checks passed: the models theory calls unbiased stayed within 5% bias with coverage
between 90% and 98%, and the models built to fail were visibly biased. M2 fixes stockouts but
not prices that react to demand; only the cost instrument (M4) fixes that.

**Best price against the simulator's true optimum** (instrumented model M4): within 0.9-3.1% for
the four more price-sensitive categories, but 9% and 17% low for Fridges and Air conditioners,
whose elasticities are close to −1, where the optimum is very sensitive. What matters is the money:
because the profit curve is flat at its peak, those price errors give up only **0.5% and 1.6%** of
the true maximum profit (0.4% on average over the six categories). The page shows that flatness
as a *near-optimal range* (every price within 1% of the best profit) and warns when the
elasticity is near −1. With every product's own cost and the default ±20% guardrails, M4 gives up
0.03% of profit on average across all 200 products.

**Forecast accuracy** (WAPE = total absolute error / total sales; lower is better):

| Data | Seasonal naive | Regression (M2) | LightGBM |
|---|---|---|---|
| Simulated market, last 8 weeks | 86.7% | 58.2% | 58.9% |
| Real sample, last 4 weeks | 48.2% | 53.0% | 40.4% |

On the simulated market the regression is within 2 points of an oracle that knows the true
demand (56.3%), and its 80% / 95% intervals cover 80.1% / 95.1%. On the real sample LightGBM
wins, and the regression over-forecasts because 47% of the sample's days are flagged as sold
out with no stock level to cap the forecast.

**Competitor forecast** (simulated market, last 12 weeks, discount week = at least 20% off):

| Model | AUC | Brier |
|---|---|---|
| Base rate | 0.458 | 0.342 |
| Same week last year | 0.870 | 0.135 |
| Logistic regression | 0.964 | 0.075 |
| LightGBM | 0.964 | 0.068 |

**Tests:** 732 fast and 16 slow backend tests (pytest), 103 frontend tests (Vitest). The slow
ones are the statistical checks above.

## Project structure

```
backend/
  pricelab/
    api/              FastAPI routers
    schema/           pydantic models: the single source of truth for every data shape
    sim/              market simulator with known true parameters
    features/         design matrix, events with build-up
    models/forward/   demand models M0-M4, standard errors
    models/accuracy/  time-split backtest, LightGBM, prediction intervals
    models/reverse/   competitor-discount drivers and forecast
    montecarlo/       Monte Carlo validation
    optimize/         what-if engine, best-price optimiser
    ingest/           upload, column mapping, validation, real-sample adapter
    overview/         dataset statistics
    export/           Excel workbook
    explain/          Claude explanations, cost cap, cache
    retail_calendar/  Georgian holidays (Orthodox Easter by Meeus' algorithm)
    jobs.py, store.py background jobs, on-disk storage
  tests/
frontend/             Vite, React, TypeScript, Tailwind, shadcn/ui, TanStack Query, Recharts
contract/             generated OpenAPI document and example responses
data/sample/          the committed real sample (CC BY 4.0)
docs/                 methods, learning notebook, architecture, API, report, screenshots
scripts/              contract, examples, learning notebook, sample, report builders
start.bat, start.sh
```

## Development

Install the test and lint tools once:

```
.venv/Scripts/python -m pip install -r backend/requirements-dev.txt     # Windows
.venv/bin/python -m pip install -r backend/requirements-dev.txt         # macOS / Linux
```

**Backend** (from `backend/`; on macOS/Linux use `../.venv/bin/python`):

```
../.venv/Scripts/python -m pytest              # fast tests (slow ones are skipped by default)
../.venv/Scripts/python -m pytest -m slow      # slow statistical tests (Monte Carlo, truth checks)
../.venv/Scripts/python -m pricelab --reload   # API server on :8000 with auto-reload
```

Lint and format (from the repository root): `.venv/Scripts/python -m ruff check backend scripts`
and `.venv/Scripts/python -m ruff format backend scripts`.

**Frontend** (from `frontend/`):

```
npm ci                # install
npm run dev           # Vite on :5173, proxying /api to the backend on :8000
npm run dev:mock      # the whole UI on mock data, no backend needed
npm test              # Vitest
npm run typecheck     # TypeScript
npm run lint          # oxlint
npm run build         # production build into frontend/dist
```

**Generated files** (from the repository root):

```
.venv/Scripts/python scripts/gen_contract.py     # contract/openapi.json, docs/API.md, frontend/src/api/schema.gen.ts
.venv/Scripts/python scripts/make_examples.py    # contract/examples/*.json (frontend mocks)
.venv/Scripts/python scripts/build_learning.py   # docs/LEARNING.md from docs/learning/*.md
.venv/Scripts/python scripts/build_report.py     # docs/PriceLab-report.pdf from docs/report/report.html (needs Chrome or Edge)
.venv/Scripts/python scripts/download_sample.py  # rebuild data/sample (add --check to only verify it)
```

`gen_contract.py --check` fails if the generated contract is stale; `backend/tests/test_contract.py`
checks the same. To rerun the Monte Carlo study:
`cd backend && ../.venv/Scripts/python -m pricelab.montecarlo.cli --out ../docs/results/montecarlo-default.json`.

## Documentation

- [Guide](docs/guide.html): start here. Every screen, every method and why it was chosen over
  the alternatives, with diagrams. Open the file in a browser (GitHub shows HTML as source).
- [Methods](docs/METHODS.md): the statistics, with formulas, assumptions and results.
- [Learning notebook](docs/LEARNING.md): every part explained in plain language.
- [Technical report (PDF)](docs/PriceLab-report.pdf): the project in three pages.
- [Architecture](docs/ARCHITECTURE.md) and [API reference](docs/API.md).
- [Demo script](docs/DEMO_SCRIPT.md): a three-minute walkthrough.
- [Real sample](data/sample/README.md): source, licence, selection and changes.

## Limitations

The important ones, with details in [METHODS.md](docs/METHODS.md#13-limitations):

- Simulated results prove the method, not facts about a market. The real sample is Chinese
  fresh-grocery data, not electronics.
- Intervals on levels (expected demand, sales, profit) cover 94% of the simulator's truth on
  average over 20 simulated markets (92% on the default one) against a nominal 95%.
  Elasticities, changes and best-price ranges are not affected.
- The low-stock flag shows a small false effect (+0.013, 84% coverage) on full-size simulated
  markets.
- The endogeneity correction (M4) needs a cost column that varies; without it the app falls back
  to the stockout-corrected model M2.
- The negative-binomial models do not converge on data that varies less than counts can (for
  example sales in kg); the importer warns. The real sample is scaled ×10 for this reason.
- When the elasticity is near −1 the best *price* is very uncertain (Air conditioners: 17% off
  the true optimum), even though the *profit* given up stays small (1.6%); the page says so.
- Competitor reactions to our price, cannibalisation between products and restocking inside a
  scenario are not modelled.

## Licence

Code: [MIT](LICENSE). The bundled sample in `data/sample/` is an extract of FreshRetailNet-50K by
Dingdong-Inc, licensed [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/); see
[its README](data/sample/README.md) for attribution and changes.
