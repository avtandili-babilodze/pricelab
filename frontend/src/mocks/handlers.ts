/**
 * MSW request handlers: every endpoint of docs/API.md answers with its example from
 * contract/examples/<operationId>.json, through the stateful MockBackend.
 *
 * Errors use the backend's body {"detail", "code"}: an analysis that has not run answers 409
 * "analysis_not_ready", what-if before drivers answers the same, validation on real data answers
 * 409 "not_simulated", and an unknown dataset 404 "not_found".
 */
import estimateExample from '@contract/examples/estimate_explanation.json'
import explainExample from '@contract/examples/explain.json'
import explainStatusExample from '@contract/examples/get_explain_status.json'
import accuracyExample from '@contract/examples/get_accuracy.json'
import competitorExample from '@contract/examples/get_competitor_forecast.json'
import driversExample from '@contract/examples/get_drivers.json'
import manifestExample from '@contract/examples/get_export_manifest.json'
import healthExample from '@contract/examples/get_health.json'
import importSchemaExample from '@contract/examples/get_import_schema.json'
import overviewExample from '@contract/examples/get_overview.json'
import seriesExample from '@contract/examples/get_product_series.json'
import defaultsExample from '@contract/examples/get_simulation_defaults.json'
import truthExample from '@contract/examples/get_truth.json'
import validationExample from '@contract/examples/get_validation.json'
import productsExample from '@contract/examples/list_products.json'
import samplesExample from '@contract/examples/list_samples.json'
import previewExample from '@contract/examples/preview_import_file.json'
import bestPriceExample from '@contract/examples/run_best_price.json'
import bestPriceTableExample from '@contract/examples/run_best_price_table.json'
import whatIfExample from '@contract/examples/run_what_if.json'
import uploadExample from '@contract/examples/upload_import_file.json'
import validateImportExample from '@contract/examples/validate_import.json'
import { delay, http, HttpResponse, type JsonBodyType } from 'msw'

import type {
  AnalysisState,
  BestPriceTable,
  BestPriceTableRequest,
  CompetitorForecastResult,
  ExplainRequest,
  ExplainSettings,
  ImportRequest,
  ProductInfo,
} from '@/api/schema.gen'

import { MockBackend } from './backend'

/** A short Georgian rendering of the example explanation, so the "ka" path can be exercised. */
const GEORGIAN_EXPLANATION =
  'ეს შედეგები სიმულირებულ მონაცემებს ეფუძნება, ამიტომ ისინი აჩვენებს, რომ მეთოდი მუშაობს, და არა ' +
  'რეალური ბაზრის ფაქტებს. ყველაზე სრული მოდელის (M4) მიხედვით, ტელევიზორების ფასის 1%-ით შემცირება ' +
  'გაყიდვებს დაახლოებით 2.2%-ით ზრდის (95%-იანი ინტერვალი: 1.9%-დან 2.5%-მდე), რაც ახლოსაა ' +
  'სიმულატორის ნამდვილ მნიშვნელობასთან. მარტივი მოდელი (M0) ფასის გავლენას თითქმის ვერ ხედავს, რადგან ' +
  'ფასდაკლებებს მიაწერს ახალი წლისა და შავი პარასკევის მაღალ მოთხოვნას. ახალი წლის წინა კვირებში ' +
  'გაყიდვები იმავე ფასად დაახლოებით 57%-ით მეტია (ინტერვალი: 47%-დან 67%-მდე). თითოეულ რიცხვს თან ' +
  'ახლავს ინტერვალი; ნაკლები პროდუქტის მქონე კატეგორიებში ის უფრო ფართოა.'

const ANALYSIS_SLUGS: Record<string, AnalysisState['kind']> = {
  drivers: 'drivers',
  accuracy: 'accuracy',
  'competitor-forecast': 'competitor_forecast',
  validation: 'validation',
}

const ANALYSIS_RESULTS: Record<AnalysisState['kind'], JsonBodyType> = {
  drivers: driversExample,
  accuracy: accuracyExample,
  competitor_forecast: competitorExample,
  validation: validationExample,
}

function error(status: number, code: string, detail: string) {
  return HttpResponse.json({ detail, code }, { status })
}

const notFound = (what: string) => error(404, 'not_found', `${what} not found.`)

/**
 * The category table as the server builds it: one category (or all), and on data without unit
 * costs either no recommendation (no cost share) or costs assumed at the share of the list price
 * (here the current price stands in for the list price).
 */
function bestPriceTableFor(body: BestPriceTableRequest, hasCost: boolean): BestPriceTable {
  const example = bestPriceTableExample as BestPriceTable
  const share = body.default_cost_share ?? null
  // The example rows are the simulator's categories; another dataset's category gets them all.
  const inCategory = example.rows.filter((row) => row.category === body.category)
  const rows = (inCategory.length > 0 ? inCategory : example.rows)
    .map((row) => {
      if (hasCost) return row
      if (share === null) {
        return {
          ...row,
          unit_cost: null,
          cost_assumed: false,
          recommended_price: null,
          range_lo: null,
          range_hi: null,
          change_pct: null,
          profit_change_pct: null,
          warning_codes: ['no_cost'],
        }
      }
      return { ...row, unit_cost: Math.round(share * row.current_price * 100) / 100, cost_assumed: true }
    })
  return { ...example, rows }
}

const notReady = (label: string) =>
  error(409, 'analysis_not_ready', `Run ${label} first: there is no result for this dataset yet.`)

export interface MockOptions {
  /** Simulated network latency in ms (0 in tests). */
  latencyMs?: number
  backend?: MockBackend
}

export function createHandlers({ latencyMs = 0, backend = new MockBackend() }: MockOptions = {}) {
  const wait = () => (latencyMs > 0 ? delay(latencyMs) : Promise.resolve())
  const products = productsExample as ProductInfo[]

  /** The dataset of a request, or a 404 response. */
  function datasetOr404(id: unknown) {
    const dataset = backend.dataset(String(id))
    return dataset ? { dataset } : { response: notFound('Dataset') }
  }

  function driversReady(datasetId: string): boolean {
    return backend.analysisState(datasetId, 'drivers')?.status === 'ready'
  }

  return [
    http.get('/api/health', async () => {
      await wait()
      return HttpResponse.json(healthExample)
    }),

    // --- Datasets ------------------------------------------------------------------------------
    http.get('/api/simulation/defaults', async () => {
      await wait()
      return HttpResponse.json(defaultsExample)
    }),
    http.post('/api/datasets/simulate', async () => {
      await wait()
      return HttpResponse.json(backend.startJob('simulate', null), { status: 202 })
    }),
    http.get('/api/datasets', async () => {
      await wait()
      return HttpResponse.json(backend.datasets)
    }),
    http.get('/api/datasets/:datasetId', async ({ params }) => {
      await wait()
      const found = datasetOr404(params.datasetId)
      return found.response ?? HttpResponse.json(found.dataset)
    }),
    http.delete('/api/datasets/:datasetId', async ({ params }) => {
      await wait()
      return backend.deleteDataset(String(params.datasetId))
        ? new HttpResponse(null, { status: 204 })
        : notFound('Dataset')
    }),
    http.get('/api/datasets/:datasetId/overview', async ({ params }) => {
      await wait()
      const found = datasetOr404(params.datasetId)
      return found.response ?? HttpResponse.json({ ...overviewExample, dataset: found.dataset })
    }),
    http.get('/api/datasets/:datasetId/products', async ({ params }) => {
      await wait()
      return datasetOr404(params.datasetId).response ?? HttpResponse.json(products)
    }),
    http.get('/api/datasets/:datasetId/products/:productId/series', async ({ params }) => {
      await wait()
      const found = datasetOr404(params.datasetId)
      if (found.response) return found.response
      const product = products.find((p) => p.product_id === params.productId)
      if (!product) return notFound('Product')
      return HttpResponse.json({ ...seriesExample, product })
    }),
    http.get('/api/datasets/:datasetId/truth', async ({ params }) => {
      await wait()
      const found = datasetOr404(params.datasetId)
      if (found.response) return found.response
      if (!found.dataset.capabilities.has_truth) {
        return error(409, 'not_simulated', 'Only simulated datasets have true parameters.')
      }
      return HttpResponse.json(truthExample)
    }),

    // --- Analyses ------------------------------------------------------------------------------
    http.post('/api/datasets/:datasetId/analyses/:slug', async ({ params }) => {
      await wait()
      const kind = ANALYSIS_SLUGS[String(params.slug)]
      if (!kind) return notFound('Analysis')
      const found = datasetOr404(params.datasetId)
      if (found.response) return found.response
      if (kind === 'validation' && !found.dataset.capabilities.has_truth) {
        return error(409, 'not_simulated', 'Validation needs simulated data with known true values.')
      }
      return HttpResponse.json(backend.startJob(kind, found.dataset.id), { status: 202 })
    }),
    http.get('/api/datasets/:datasetId/analyses/:slug', async ({ params }) => {
      await wait()
      const kind = ANALYSIS_SLUGS[String(params.slug)]
      if (!kind) return notFound('Analysis')
      const found = datasetOr404(params.datasetId)
      if (found.response) return found.response
      if (backend.analysisState(found.dataset.id, kind)?.status !== 'ready') return notReady(kind.replace('_', ' '))
      if (kind === 'competitor_forecast' && !found.dataset.capabilities.has_competitors) {
        // The real server answers with available=false rather than an error.
        const unavailable: CompetitorForecastResult = {
          ...(competitorExample as CompetitorForecastResult),
          dataset_id: found.dataset.id,
          available: false,
          unavailable_reason:
            'This dataset has no competitor prices, so there is nothing to forecast. Upload a competitor_prices table to enable it.',
          as_of: null,
          chosen_model: null,
          drivers: [],
          forecast: [],
          metrics: [],
          calibration: [],
          notes: [],
        }
        return HttpResponse.json(unavailable)
      }
      return HttpResponse.json(ANALYSIS_RESULTS[kind])
    }),

    // --- Scenarios -----------------------------------------------------------------------------
    http.post('/api/datasets/:datasetId/what-if', async ({ params }) => {
      await wait()
      const found = datasetOr404(params.datasetId)
      if (found.response) return found.response
      if (!driversReady(found.dataset.id)) return notReady('Drivers')
      return HttpResponse.json(whatIfExample)
    }),
    http.post('/api/datasets/:datasetId/best-price', async ({ params }) => {
      await wait()
      const found = datasetOr404(params.datasetId)
      if (found.response) return found.response
      if (!driversReady(found.dataset.id)) return notReady('Drivers')
      return HttpResponse.json(bestPriceExample)
    }),
    http.post('/api/datasets/:datasetId/best-price/table', async ({ params, request }) => {
      await wait()
      const found = datasetOr404(params.datasetId)
      if (found.response) return found.response
      if (!driversReady(found.dataset.id)) return notReady('Drivers')
      const body = (await request.json()) as BestPriceTableRequest
      return HttpResponse.json(bestPriceTableFor(body, found.dataset.capabilities.has_cost))
    }),

    // --- Jobs ----------------------------------------------------------------------------------
    http.get('/api/jobs', async () => {
      await wait()
      return HttpResponse.json(backend.listJobs())
    }),
    http.get('/api/jobs/:jobId', async ({ params }) => {
      await wait()
      const job = backend.pollJob(String(params.jobId))
      return job ? HttpResponse.json(job) : notFound('Job')
    }),
    http.post('/api/jobs/:jobId/cancel', async ({ params }) => {
      await wait()
      const job = backend.cancelJob(String(params.jobId))
      return job ? HttpResponse.json(job) : notFound('Job')
    }),

    // --- Imports and samples -------------------------------------------------------------------
    http.get('/api/imports/schema', async () => {
      await wait()
      return HttpResponse.json(importSchemaExample)
    }),
    http.post('/api/imports/files', async ({ request }) => {
      await wait()
      let table: string = uploadExample.table
      let filename: string = uploadExample.filename
      try {
        const form = await request.formData()
        const file = form.get('file')
        table = String(form.get('table') ?? table)
        // Under Node the parsed part is undici's File, not the DOM's: check the shape, not the class.
        if (typeof file === 'object' && file !== null && 'name' in file) filename = String(file.name)
      } catch {
        // A body the mock cannot parse (jsdom's FormData under Node): answer with the example.
      }
      return HttpResponse.json({ ...uploadExample, filename, table }, { status: 201 })
    }),
    http.get('/api/imports/files/:fileId', async ({ params, request }) => {
      await wait()
      const url = new URL(request.url)
      return HttpResponse.json({
        ...previewExample,
        file_id: String(params.fileId),
        table: url.searchParams.get('table') ?? previewExample.table,
        sheet: url.searchParams.get('sheet') ?? previewExample.sheet,
      })
    }),
    http.post('/api/imports/validate', async () => {
      await wait()
      return HttpResponse.json(validateImportExample)
    }),
    http.post('/api/imports/commit', async ({ request }) => {
      await wait()
      const body = (await request.json()) as ImportRequest
      // The currency defaults to GEL when the request leaves it out; null means unknown.
      return HttpResponse.json(backend.commitImport(body.name, body.currency === undefined ? 'GEL' : body.currency), { status: 201 })
    }),
    http.get('/api/samples', async () => {
      await wait()
      return HttpResponse.json(samplesExample)
    }),
    http.post('/api/samples/:sampleId/load', async ({ params }) => {
      await wait()
      if (!samplesExample.some((s) => s.id === params.sampleId)) return notFound('Sample')
      return HttpResponse.json(backend.startJob('load_sample', null), { status: 202 })
    }),

    // --- Explain and export --------------------------------------------------------------------
    http.get('/api/explain/status', async () => {
      await wait()
      return HttpResponse.json(explainStatusExample)
    }),
    http.put('/api/explain/settings', async ({ request }) => {
      await wait()
      const settings = (await request.json()) as ExplainSettings
      return HttpResponse.json({
        ...explainStatusExample,
        model: settings.model,
        session_cap_usd: settings.session_cap_usd,
      })
    }),
    http.post('/api/explain/estimate', async ({ request }) => {
      await wait()
      const body = (await request.json()) as ExplainRequest
      return HttpResponse.json({ ...estimateExample, page: body.page, language: body.language ?? 'en' })
    }),
    http.post('/api/explain', async ({ request }) => {
      await wait()
      const body = (await request.json()) as ExplainRequest
      const language = body.language ?? 'en'
      return HttpResponse.json({
        ...explainExample,
        language,
        text: language === 'ka' ? GEORGIAN_EXPLANATION : explainExample.text,
      })
    }),
    http.get('/api/datasets/:datasetId/export/manifest', async ({ params }) => {
      await wait()
      const found = datasetOr404(params.datasetId)
      return found.response ?? HttpResponse.json({ ...manifestExample, dataset_id: found.dataset.id })
    }),
  ]
}
