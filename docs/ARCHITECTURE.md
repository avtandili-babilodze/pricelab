# PriceLab architecture

PriceLab is a local web app: a **FastAPI** backend (Python 3.12) that does the statistics and
serves a **React + TypeScript** frontend. Everything runs on `localhost`; the only network call is
the optional AI explanation.

```
browser ──HTTP /api──▶ FastAPI routers (backend/pricelab/api)
                          │
                          ├─ jobs.py ── background thread pool for slow work (fits, Monte Carlo)
                          ├─ store.py ─ data/cache/: datasets (parquet) + results (JSON) + fitted models
                          │
                          └─ service packages (pure Python, no web code):
                               sim/  retail_calendar/  features/  models/forward/  montecarlo/
                               ingest/  overview/  models/reverse/  models/accuracy/
                               optimize/  export/  explain/
```

## The contract

`backend/pricelab/schema/` is the single source of truth for data shapes:

| Module | What it defines |
|---|---|
| `tables.py` | The four input tables (`own_sales`, `competitor_prices`, `products`, `calendar`) as column specs, and `Dataset`, the in-memory container every model takes |
| `simulation.py` | `SimulationConfig` (simulator settings) and `SimulationTruth` (`truth.json`) |
| `datasets.py` | Dataset summaries, overview statistics, products, time series |
| `analyses.py` | Results of the four job-based analyses: drivers (M0-M4), validation, accuracy, competitor forecast |
| `scenarios.py` | What-if and best-price requests and results |
| `imports.py` | Upload previews, column mapping, the data-validation report |
| `explain.py` | AI explanation, export manifest, samples, health |
| `bundle.py` | `ResultBundle`: all stored results of one dataset (input to Export and Explain) |

From these models, `scripts/gen_contract.py` generates `contract/openapi.json`,
[`docs/API.md`](API.md) and the TypeScript types in `frontend/src/api/schema.gen.ts`.
`scripts/make_examples.py` writes one example response per endpoint to `contract/examples/`;
the frontend uses them as mocks, and `backend/tests/test_contract.py` checks that they match the
models and that the generated files are current.

## The demand-model interface

`backend/pricelab/models/demand.py` is the second piece of shared contract. It defines:

- the **scenario table** (`SCENARIO_COLUMNS`): "this product, on these days, at this price, with
  competitors and stock like this", which every model predicts from;
- `scenario_from_history(dataset)`: the dataset's own history in that form, with the shared
  definitions of the cheapest in-stock competitor price and the competitor out-of-stock share;
- the `DemandModel` protocol: `predict_mean(scenario, params)`, `elasticity(product_id)`,
  `draw_params(n, rng)`, plus `params`, `cov` and `dispersion`.

The forward models (M0-M4) implement `DemandModel`; the what-if engine, the optimiser and the
accuracy backtest consume it. That is what lets them be built in parallel.

## Service interfaces

The API layer calls these functions. Each package keeps its internals private and exposes only
what is listed here (their signatures and docstrings are in each package's `__init__.py`).

| Package | Public functions | Used by |
|---|---|---|
| `retail_calendar` | `build_calendar`, `event_spans`, `orthodox_easter`, `event_label` | simulator, importer, models |
| `sim` | `simulate_market(config, dataset_id=, progress=) -> Dataset` | API, Monte Carlo |
| `models.forward` | `fit_drivers(dataset, config, progress=) -> DriversFit` | API, Monte Carlo, optimiser |
| `montecarlo` | `run_validation(dataset, config, drivers=, progress=) -> ValidationResult` | API |
| `ingest` | `table_infos`, `save_upload`, `preview_upload`, `validate_import`, `build_dataset`, `list_samples`, `load_sample` | API |
| `overview` | `dataset_summary`, `quality_report`, `dataset_overview`, `list_products`, `product_series` | API |
| `models.reverse` | `run_competitor_forecast(dataset, config, progress=)` | API |
| `models.accuracy` | `run_accuracy(dataset, config, progress=)` | API |
| `optimize` | `what_if`, `best_price`, `best_price_table` (each takes the dataset and a `DriversFit`) | API |
| `export` | `export_manifest(bundle)`, `build_workbook(bundle) -> bytes` | API |
| `explain` | `Explainer` (status, settings, estimate, explain) | API |

Conventions for all service code:

- **Progress:** long-running functions take `progress: ProgressFn` (see `progress.py`) and call
  it regularly; that is also how they notice cancellation.
- **Errors:** raise the classes in `errors.py` (`NotFound`, `NotSimulated`, `InvalidInput`, ...),
  never FastAPI exceptions. The API turns them into `{"detail", "code"}` JSON responses.
- **Reproducibility:** everything random takes a seed and uses `numpy.random.default_rng`.
- **No NaN in results:** pydantic rejects NaN and infinity, so convert missing values to `None`.

## Data on disk

`data/cache/` (git-ignored) holds everything the app saves; `store.py` documents the layout.
`data/sample/` may hold a small committed sample of real data.

## Frontend

`frontend/` is Vite + React + TypeScript with Tailwind, shadcn/ui, TanStack Query and React
Router. In development, `npm run dev` serves it on port 5173 and proxies `/api` to the backend
on port 8000; in production FastAPI serves the built `frontend/dist` itself.

## Tests and checks

- Backend: `cd backend && ../.venv/Scripts/python -m pytest` (add `-m slow` for the long Monte
  Carlo tests). Lint: `ruff check backend scripts`, format: `ruff format backend scripts`.
- Frontend: `npm run typecheck`, `npm run lint`, `npm test`, `npm run build`.
