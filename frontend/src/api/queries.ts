/**
 * TanStack Query hooks and query keys for every read endpoint.
 *
 * Caching rules:
 * - Dataset-scoped keys start with the dataset id, so deleting a dataset drops all of them.
 * - Analysis results live under ["analysis", datasetId, kind]; a finished job invalidates them.
 * - Scenario calls (what-if, best price) are POSTs but pure functions of their body, so they are
 *   cached as queries keyed by the body; `placeholderData` keeps the previous answer on screen
 *   while a new one loads (no layout jump while dragging a slider).
 */
import {
  keepPreviousData,
  QueryClient,
  useQuery,
  type QueryKey,
  type UseQueryResult,
} from '@tanstack/react-query'

import { isApiError, type ApiError } from './client'
import * as api from './endpoints'
import type {
  AccuracyResult,
  AnalysisState,
  CompetitorForecastResult,
  DriversResult,
  ExplainRequest,
  ValidationResult,
} from './schema.gen'

export type AnalysisKind = AnalysisState['kind']

export interface AnalysisResultMap {
  drivers: DriversResult
  accuracy: AccuracyResult
  competitor_forecast: CompetitorForecastResult
  validation: ValidationResult
}

export const queryKeys = {
  health: ['health'] as const,
  simulationDefaults: ['simulation-defaults'] as const,
  datasets: ['datasets'] as const,
  dataset: (id: string) => ['dataset', id] as const,
  overview: (id: string) => ['dataset', id, 'overview'] as const,
  products: (id: string) => ['dataset', id, 'products'] as const,
  series: (id: string, productId: string) => ['dataset', id, 'series', productId] as const,
  truth: (id: string) => ['dataset', id, 'truth'] as const,
  analysis: (id: string, kind: AnalysisKind) => ['dataset', id, 'analysis', kind] as const,
  /** Everything computed from the drivers fit: what-if and best-price answers. */
  scenarios: (id: string) => ['dataset', id, 'scenario'] as const,
  whatIf: (id: string, body: api.WhatIfRequestBody) => ['dataset', id, 'scenario', 'what-if', body] as const,
  bestPrice: (id: string, body: api.BestPriceRequestBody) =>
    ['dataset', id, 'scenario', 'best-price', body] as const,
  bestPriceTable: (id: string, body: api.BestPriceTableRequestBody) =>
    ['dataset', id, 'scenario', 'best-price-table', body] as const,
  exportManifest: (id: string) => ['dataset', id, 'export-manifest'] as const,
  jobs: ['jobs'] as const,
  job: (jobId: string) => ['job', jobId] as const,
  importSchema: ['import-schema'] as const,
  samples: ['samples'] as const,
  explainStatus: ['explain-status'] as const,
  explainEstimate: (body: ExplainRequest) => ['explain-estimate', body] as const,
} satisfies Record<string, QueryKey | ((...args: never[]) => QueryKey)>

/**
 * Client errors (4xx) are answers, not glitches: retrying "analysis not ready" or "not found"
 * only delays the empty state. Network errors and 5xx get two quick retries.
 */
export function shouldRetry(failureCount: number, error: unknown): boolean {
  if (isApiError(error) && error.status >= 400 && error.status < 500) return false
  return failureCount < 2
}

export function createQueryClient(): QueryClient {
  return new QueryClient({
    defaultOptions: {
      queries: { retry: shouldRetry, staleTime: 30_000, refetchOnWindowFocus: false },
      mutations: { retry: false },
    },
  })
}

// --- Reads -------------------------------------------------------------------------------------

export const useHealth = () => useQuery({ queryKey: queryKeys.health, queryFn: api.getHealth, staleTime: 60_000 })

export const useDatasets = () => useQuery({ queryKey: queryKeys.datasets, queryFn: api.listDatasets })

export const useDataset = (id: string | undefined) =>
  useQuery({
    queryKey: queryKeys.dataset(id ?? ''),
    queryFn: () => api.getDataset(id ?? ''),
    enabled: Boolean(id),
  })

export const useOverview = (id: string) =>
  useQuery({ queryKey: queryKeys.overview(id), queryFn: () => api.getOverview(id) })

export const useProducts = (id: string) =>
  useQuery({ queryKey: queryKeys.products(id), queryFn: () => api.listProducts(id), staleTime: 300_000 })

export const useProductSeries = (id: string, productId: string | undefined) =>
  useQuery({
    queryKey: queryKeys.series(id, productId ?? ''),
    queryFn: () => api.getProductSeries(id, productId ?? ''),
    enabled: Boolean(productId),
    placeholderData: keepPreviousData,
    staleTime: 300_000,
  })

export const useSimulationDefaults = () =>
  useQuery({ queryKey: queryKeys.simulationDefaults, queryFn: api.getSimulationDefaults, staleTime: Infinity })

const analysisFetchers: { [K in AnalysisKind]: (id: string) => Promise<AnalysisResultMap[K]> } = {
  drivers: api.getDrivers,
  accuracy: api.getAccuracy,
  competitor_forecast: api.getCompetitorForecast,
  validation: api.getValidation,
}

/** The latest stored result of one analysis; fails with code "analysis_not_ready" until it ran. */
export function useAnalysis<K extends AnalysisKind>(
  id: string,
  kind: K,
): UseQueryResult<AnalysisResultMap[K], ApiError> {
  return useQuery<AnalysisResultMap[K], ApiError>({
    queryKey: queryKeys.analysis(id, kind),
    queryFn: () => analysisFetchers[kind](id),
  })
}

export const useWhatIf = (id: string, body: api.WhatIfRequestBody | null) =>
  useQuery<Awaited<ReturnType<typeof api.runWhatIf>>, ApiError>({
    queryKey: queryKeys.whatIf(id, body ?? { product_id: '' }),
    queryFn: () => api.runWhatIf(id, body ?? { product_id: '' }),
    enabled: body !== null && body.product_id !== '',
    placeholderData: keepPreviousData,
    staleTime: Infinity,
  })

export const useBestPrice = (id: string, body: api.BestPriceRequestBody | null) =>
  useQuery<Awaited<ReturnType<typeof api.runBestPrice>>, ApiError>({
    queryKey: queryKeys.bestPrice(id, body ?? { product_id: '' }),
    queryFn: () => api.runBestPrice(id, body ?? { product_id: '' }),
    enabled: body !== null && body.product_id !== '',
    placeholderData: keepPreviousData,
    staleTime: Infinity,
  })

export const useBestPriceTable = (id: string, body: api.BestPriceTableRequestBody, enabled = true) =>
  useQuery<Awaited<ReturnType<typeof api.runBestPriceTable>>, ApiError>({
    queryKey: queryKeys.bestPriceTable(id, body),
    queryFn: () => api.runBestPriceTable(id, body),
    enabled,
    placeholderData: keepPreviousData,
    staleTime: Infinity,
  })

export const useExportManifest = (id: string) =>
  useQuery({ queryKey: queryKeys.exportManifest(id), queryFn: () => api.getExportManifest(id) })

export const useImportSchema = () =>
  useQuery({ queryKey: queryKeys.importSchema, queryFn: api.getImportSchema, staleTime: Infinity })

export const useSamples = () => useQuery({ queryKey: queryKeys.samples, queryFn: api.listSamples })

export const useExplainStatus = () =>
  useQuery({ queryKey: queryKeys.explainStatus, queryFn: api.getExplainStatus, staleTime: 10_000 })

export const useJobs = (pollWhileRunning: boolean) =>
  useQuery({
    queryKey: queryKeys.jobs,
    queryFn: api.listJobs,
    refetchInterval: (query) =>
      pollWhileRunning || query.state.data?.some((job) => job.state === 'queued' || job.state === 'running')
        ? 2000
        : false,
  })
