/**
 * The typed API client: one function per operation id in docs/API.md.
 *
 * Response and request types are derived from `operations` in the generated schema.gen.ts, so a
 * contract change that breaks a call site fails the type check. Function names are the
 * operation ids in camelCase (get_drivers -> getDrivers).
 */
import { apiUrl, request } from './client'
import type {
  AccuracyConfigInput,
  BestPriceRequest,
  BestPriceTableRequest,
  CompetitorForecastConfigInput,
  DriversConfig,
  ExplainRequest,
  ExplainSettings,
  GuardrailsInput,
  ImportRequest,
  SimulationConfigInput,
  ValidationConfigInput,
  WhatIfRequest,
  operations,
} from './schema.gen'

type OperationId = keyof operations
type SuccessStatus = 200 | 201 | 202
type JsonContent<T> = T extends { content: { 'application/json': infer J } } ? J : never

/** The JSON body of an operation's success response. */
export type ResponseOf<Op extends OperationId> = JsonContent<
  operations[Op]['responses'][Extract<keyof operations[Op]['responses'], SuccessStatus>]
>

/**
 * Make fields that have a server-side default optional.
 *
 * The generated Input types mark scalar fields with defaults as required (openapi-typescript's
 * default-non-nullable behaviour), although the API accepts them omitted. These aliases state
 * exactly which fields the server fills in, per docs/API.md.
 */
type Defaulted<T, K extends keyof T> = Omit<T, K> & Partial<Pick<T, K>>

export type SimulationRequest = Partial<SimulationConfigInput>
export type AccuracyRequest = Partial<AccuracyConfigInput>
export type CompetitorForecastRequest = Partial<CompetitorForecastConfigInput>
export type ValidationRequest = Partial<ValidationConfigInput>
export type GuardrailsRequest = Partial<GuardrailsInput>
export type WhatIfRequestBody = Defaulted<WhatIfRequest, 'days' | 'n_draws'>
export type BestPriceRequestBody = Defaulted<Omit<BestPriceRequest, 'guardrails'>, 'days' | 'n_draws'> & {
  guardrails?: GuardrailsRequest
}
export type BestPriceTableRequestBody = Defaulted<
  Omit<BestPriceTableRequest, 'guardrails'>,
  'days' | 'n_draws'
> & { guardrails?: GuardrailsRequest }
export type ExplainRequestBody = Defaulted<ExplainRequest, 'language'>
export type ImportTableName = ImportRequest['tables'][number]['table']

const enc = encodeURIComponent

// --- Health ------------------------------------------------------------------------------------

export const getHealth = () => request<ResponseOf<'get_health'>>('GET', '/health')

// --- Datasets ----------------------------------------------------------------------------------

export const getSimulationDefaults = () =>
  request<ResponseOf<'get_simulation_defaults'>>('GET', '/simulation/defaults')

export const simulateDataset = (config: SimulationRequest) =>
  request<ResponseOf<'simulate_dataset'>>('POST', '/datasets/simulate', { json: config })

export const listDatasets = () => request<ResponseOf<'list_datasets'>>('GET', '/datasets')

export const getDataset = (datasetId: string) =>
  request<ResponseOf<'get_dataset'>>('GET', `/datasets/${enc(datasetId)}`)

export const deleteDataset = (datasetId: string) =>
  request<void>('DELETE', `/datasets/${enc(datasetId)}`)

export const getOverview = (datasetId: string) =>
  request<ResponseOf<'get_overview'>>('GET', `/datasets/${enc(datasetId)}/overview`)

export const listProducts = (datasetId: string) =>
  request<ResponseOf<'list_products'>>('GET', `/datasets/${enc(datasetId)}/products`)

export const getProductSeries = (datasetId: string, productId: string) =>
  request<ResponseOf<'get_product_series'>>(
    'GET',
    `/datasets/${enc(datasetId)}/products/${enc(productId)}/series`,
  )

export const getTruth = (datasetId: string) =>
  request<ResponseOf<'get_truth'>>('GET', `/datasets/${enc(datasetId)}/truth`)

// --- Analyses ----------------------------------------------------------------------------------

const analysisPath = (datasetId: string, slug: string) => `/datasets/${enc(datasetId)}/analyses/${slug}`

export const runDrivers = (datasetId: string, config: DriversConfig = {}) =>
  request<ResponseOf<'run_drivers'>>('POST', analysisPath(datasetId, 'drivers'), { json: config })

export const getDrivers = (datasetId: string) =>
  request<ResponseOf<'get_drivers'>>('GET', analysisPath(datasetId, 'drivers'))

export const runAccuracy = (datasetId: string, config: AccuracyRequest = {}) =>
  request<ResponseOf<'run_accuracy'>>('POST', analysisPath(datasetId, 'accuracy'), { json: config })

export const getAccuracy = (datasetId: string) =>
  request<ResponseOf<'get_accuracy'>>('GET', analysisPath(datasetId, 'accuracy'))

export const runCompetitorForecast = (datasetId: string, config: CompetitorForecastRequest = {}) =>
  request<ResponseOf<'run_competitor_forecast'>>(
    'POST',
    analysisPath(datasetId, 'competitor-forecast'),
    { json: config },
  )

export const getCompetitorForecast = (datasetId: string) =>
  request<ResponseOf<'get_competitor_forecast'>>('GET', analysisPath(datasetId, 'competitor-forecast'))

export const runValidation = (datasetId: string, config: ValidationRequest = {}) =>
  request<ResponseOf<'run_validation'>>('POST', analysisPath(datasetId, 'validation'), { json: config })

export const getValidation = (datasetId: string) =>
  request<ResponseOf<'get_validation'>>('GET', analysisPath(datasetId, 'validation'))

// --- Scenarios ---------------------------------------------------------------------------------

export const runWhatIf = (datasetId: string, body: WhatIfRequestBody) =>
  request<ResponseOf<'run_what_if'>>('POST', `/datasets/${enc(datasetId)}/what-if`, { json: body })

export const runBestPrice = (datasetId: string, body: BestPriceRequestBody) =>
  request<ResponseOf<'run_best_price'>>('POST', `/datasets/${enc(datasetId)}/best-price`, { json: body })

export const runBestPriceTable = (datasetId: string, body: BestPriceTableRequestBody) =>
  request<ResponseOf<'run_best_price_table'>>('POST', `/datasets/${enc(datasetId)}/best-price/table`, {
    json: body,
  })

// --- Jobs --------------------------------------------------------------------------------------

export const listJobs = () => request<ResponseOf<'list_jobs'>>('GET', '/jobs')

export const getJob = (jobId: string) => request<ResponseOf<'get_job'>>('GET', `/jobs/${enc(jobId)}`)

export const cancelJob = (jobId: string) =>
  request<ResponseOf<'cancel_job'>>('POST', `/jobs/${enc(jobId)}/cancel`)

// --- Imports and samples -----------------------------------------------------------------------

export const getImportSchema = () => request<ResponseOf<'get_import_schema'>>('GET', '/imports/schema')

export function uploadImportFile(file: File, table: ImportTableName, sheet?: string | null) {
  const form = new FormData()
  form.append('file', file)
  form.append('table', table)
  if (sheet) form.append('sheet', sheet)
  return request<ResponseOf<'upload_import_file'>>('POST', '/imports/files', { form })
}

export const previewImportFile = (fileId: string, table: ImportTableName, sheet?: string | null) =>
  request<ResponseOf<'preview_import_file'>>('GET', `/imports/files/${enc(fileId)}`, {
    query: { table, sheet },
  })

export const validateImport = (body: ImportRequest) =>
  request<ResponseOf<'validate_import'>>('POST', '/imports/validate', { json: body })

export const commitImport = (body: ImportRequest) =>
  request<ResponseOf<'commit_import'>>('POST', '/imports/commit', { json: body })

export const listSamples = () => request<ResponseOf<'list_samples'>>('GET', '/samples')

export const loadSample = (sampleId: string) =>
  request<ResponseOf<'load_sample'>>('POST', `/samples/${enc(sampleId)}/load`)

// --- Explain and export ------------------------------------------------------------------------

export const getExplainStatus = () => request<ResponseOf<'get_explain_status'>>('GET', '/explain/status')

export const updateExplainSettings = (settings: ExplainSettings) =>
  request<ResponseOf<'update_explain_settings'>>('PUT', '/explain/settings', { json: settings })

export const estimateExplanation = (body: ExplainRequestBody) =>
  request<ResponseOf<'estimate_explanation'>>('POST', '/explain/estimate', { json: body })

export const explain = (body: ExplainRequestBody) =>
  request<ResponseOf<'explain'>>('POST', '/explain', { json: body })

export const getExportManifest = (datasetId: string) =>
  request<ResponseOf<'get_export_manifest'>>('GET', `/datasets/${enc(datasetId)}/export/manifest`)

/** download_export: the workbook is a file, so the UI links to this URL instead of fetching JSON. */
export const downloadExportUrl = (datasetId: string) => apiUrl(`/datasets/${enc(datasetId)}/export.xlsx`)
