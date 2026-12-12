/**
 * Legend entries and series colours shared by a chart and the page around it. Kept apart from
 * the chart components so those files export components only (React Fast Refresh).
 */
import type { ProductSeries } from '@/api/schema.gen'
import { FORECAST_MODEL_COLORS, REFERENCE_INK, SERIES_COLORS } from '@/lib/vocabulary'

import type { LegendItem } from './Legend'

export const FORECAST_MODEL_KEYS = ['seasonal_naive', 'glm', 'lightgbm'] as const

export function competitorColor(index: number): string {
  return SERIES_COLORS[(index + 1) % SERIES_COLORS.length] ?? 'var(--series-2)'
}

export function priceLegend(series: ProductSeries): LegendItem[] {
  return [
    { label: 'Our price', color: SERIES_COLORS[0], key: 'line' },
    ...series.competitors.map((c, i) => ({ label: c.competitor, color: competitorColor(i), key: 'line' as const })),
    { label: 'Our discount', color: 'var(--series-1)', key: 'band' },
    { label: 'Holiday or event', color: 'var(--chart-band)', key: 'band' },
  ]
}

export function salesLegend(series: ProductSeries): LegendItem[] {
  const hasDemand = series.points.some((p) => p.true_demand !== null)
  return [
    { label: 'Units sold per week', color: SERIES_COLORS[0], key: 'rect' },
    ...(hasDemand ? [{ label: 'True demand (simulator)', color: REFERENCE_INK, key: 'line' as const }] : []),
    { label: 'Sold out', color: 'var(--status-critical)', key: 'band' },
  ]
}

export function predVsActualLegend(labels: Map<string, string>): LegendItem[] {
  return [
    { label: 'Actual', color: REFERENCE_INK, key: 'line' },
    ...FORECAST_MODEL_KEYS.map((k) => ({ label: labels.get(k) ?? k, color: FORECAST_MODEL_COLORS[k], key: 'line' as const })),
  ]
}

/** The near-optimal wash: a colour of its own, so it never reads as the 95% band around the curve. */
export const NEAR_OPTIMAL_COLOR = 'var(--series-3)'

/** Legend of the profit curve; optional marks are listed only when the chart draws them. */
export function profitCurveLegend({
  nearOptimal,
  bestRange,
  extrapolation,
}: {
  nearOptimal: boolean
  bestRange: boolean
  extrapolation: boolean
}): LegendItem[] {
  return [
    { label: 'Expected profit', color: 'var(--series-1)', key: 'line' },
    { label: '95% band', color: 'var(--series-1)', key: 'band' },
    ...(nearOptimal ? [{ label: 'Within 1% of the best profit', color: NEAR_OPTIMAL_COLOR, key: 'band' as const }] : []),
    ...(bestRange ? [{ label: 'Best price in 95% of draws', color: 'var(--series-1)', key: 'whisker' as const }] : []),
    ...(extrapolation ? [{ label: 'Prices never seen', color: 'var(--chart-band)', key: 'band' as const }] : []),
    { label: 'Current price', color: 'var(--muted-ink)', key: 'dashed' },
  ]
}
