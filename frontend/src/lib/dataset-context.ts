/**
 * The current dataset lives in the URL (/d/:datasetId/...). Pages under that route read it from
 * the outlet context the dataset layout provides; the last one opened is remembered so the
 * navigation works from the Data page too.
 */
import { useOutletContext } from 'react-router'

import type { DatasetSummary } from '@/api/schema.gen'

import type { MoneyUnit } from './format'

export interface DatasetContext {
  dataset: DatasetSummary
}

export function useCurrentDataset(): DatasetSummary {
  return useOutletContext<DatasetContext>().dataset
}

/**
 * The unit money is shown in. The bundled sample (FreshRetailNet) has no absolute prices: its
 * prices are ratios to a list price of 1, so its amounts are in list-price units, not lari.
 * The contract has no price-unit field yet, so the source decides.
 */
export function moneyUnitOf(dataset: Pick<DatasetSummary, 'source'>): MoneyUnit {
  return dataset.source === 'sample' ? 'list' : 'gel'
}

const LAST_DATASET_KEY = 'pricelab:last-dataset'

export function rememberDataset(id: string): void {
  try {
    localStorage.setItem(LAST_DATASET_KEY, id)
  } catch {
    // Private mode or storage disabled: navigation simply starts from the Data page.
  }
}

export function lastDatasetId(): string | null {
  try {
    return localStorage.getItem(LAST_DATASET_KEY)
  } catch {
    return null
  }
}

export function forgetDataset(id: string): void {
  if (lastDatasetId() === id) {
    try {
      localStorage.removeItem(LAST_DATASET_KEY)
    } catch {
      // Ignore: nothing to forget.
    }
  }
}

/** Dataset-scoped page paths, in navigation order. */
export const DATASET_PAGES = [
  'overview',
  'drivers',
  'what-if',
  'best-price',
  'competitors',
  'accuracy',
  'validation',
  'export',
] as const

export type DatasetPage = (typeof DATASET_PAGES)[number]

export const datasetPath = (datasetId: string, page: DatasetPage) => `/d/${encodeURIComponent(datasetId)}/${page}`
