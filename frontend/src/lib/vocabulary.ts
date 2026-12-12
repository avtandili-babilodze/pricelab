/**
 * Names, colours and short explanations for the things the API returns: models, analyses,
 * estimate groups. One place, so every page says "M2 Stockout-corrected" the same way and a
 * model keeps its colour on every chart (colour follows the entity, never its rank).
 */
import type { AnalysisKind } from '@/api/queries'
import type { ClassifierMetrics, Estimate, ForecastMetrics, ModelFit } from '@/api/schema.gen'

export type ModelId = ModelFit['model_id']

export const MODEL_IDS: readonly ModelId[] = ['M0', 'M1', 'M2', 'M3', 'M4']

export const MODEL_SHORT_NAMES: Record<ModelId, string> = {
  M0: 'Naive OLS',
  M1: 'Controlled GLM',
  M2: 'Stockout-corrected',
  M3: 'Shrunk per category',
  M4: 'Instrumented (IV)',
}

/** Naive models ignore censoring and endogeneity; corrected ones address them. */
export const NAIVE_MODELS: readonly ModelId[] = ['M0', 'M1']
export const CORRECTED_MODELS: readonly ModelId[] = ['M2', 'M3', 'M4']

/** Categorical slots in fixed order: M0 is slot 1 ... M4 is slot 5. */
export const MODEL_COLORS: Record<ModelId, string> = {
  M0: 'var(--series-1)',
  M1: 'var(--series-2)',
  M2: 'var(--series-3)',
  M3: 'var(--series-4)',
  M4: 'var(--series-5)',
}

export const SERIES_COLORS = [
  'var(--series-1)',
  'var(--series-2)',
  'var(--series-3)',
  'var(--series-4)',
  'var(--series-5)',
  'var(--series-6)',
  'var(--series-7)',
  'var(--series-8)',
] as const

/** Ink for reference marks (true values, "actual"), which are not a categorical series. */
export const REFERENCE_INK = 'var(--ink)'
export const DEEMPHASIS_INK = '#a3acb8'

export const ANALYSIS_LABELS: Record<AnalysisKind, string> = {
  drivers: 'Drivers',
  accuracy: 'Accuracy',
  competitor_forecast: 'Competitor forecast',
  validation: 'Validation',
}

export const FORECAST_MODEL_COLORS: Record<ForecastMetrics['model_id'], string> = {
  seasonal_naive: 'var(--series-1)',
  glm: 'var(--series-2)',
  lightgbm: 'var(--series-3)',
}

/** Short names for prose and compact labels (the API's labels carry details in brackets). */
export const FORECAST_MODEL_SHORT: Record<ForecastMetrics['model_id'], string> = {
  seasonal_naive: 'Seasonal naive',
  glm: 'Regression (GLM)',
  lightgbm: 'LightGBM',
}

/** The same models as they read inside a sentence. */
export const FORECAST_MODEL_PROSE: Record<ForecastMetrics['model_id'], string> = {
  seasonal_naive: 'the seasonal-naive baseline',
  glm: 'the regression (GLM)',
  lightgbm: 'LightGBM',
}

export const CLASSIFIER_COLORS: Record<ClassifierMetrics['model_id'], string> = {
  logistic: 'var(--series-1)',
  lightgbm: 'var(--series-2)',
  base_rate: DEEMPHASIS_INK,
  last_year: DEEMPHASIS_INK,
}

export const ESTIMATE_GROUP_LABELS: Record<Estimate['group'], string> = {
  own_price: 'Own-price elasticity',
  cross_price: 'Competitor price',
  event: 'Events',
  competitor_stockout: 'Competitor stockouts',
  own_stock: 'Own stock',
  seasonality: 'Seasonality',
  control_function: 'Control function',
  competitor_behaviour: 'Competitor behaviour',
  dispersion: 'Dispersion',
  other: 'Other',
}

export const SOURCE_LABELS = { simulated: 'Simulated', upload: 'Upload', sample: 'Sample' } as const

/** The import tables in words (the API names them own_sales, competitor_prices, ...). */
export const TABLE_LABELS: Record<string, string> = {
  own_sales: 'Your sales',
  competitor_prices: 'Competitor prices',
  products: 'Products',
  product: 'Products',
  calendar: 'Calendar',
}
