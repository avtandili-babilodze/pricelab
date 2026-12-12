/**
 * Small pure helpers for the Best price page: reading a typed unit cost or cost share, deciding
 * whether a range is worth printing, what the profit chart draws, and the plain sentences about
 * the near-optimal prices and the profit gain.
 */
import type { BestPriceResult } from '@/api/schema.gen'

import type { ValueFormatter } from './format'

/**
 * A unit cost typed by hand: "0.6", "0,60" (decimal comma) or " 1 426.25 " -> a positive number;
 * anything else (empty, zero, negative, not a number) -> null.
 */
export function parseCost(text: string): number | null {
  const cleaned = text.trim().replace(/\s/g, '').replace(',', '.')
  if (!/^\d*\.?\d+$|^\d+\.$/.test(cleaned)) return null
  const value = Number(cleaned)
  return Number.isFinite(value) && value > 0 ? value : null
}

/**
 * A cost share typed as a percentage of the list price: "60" -> 0.6, "62,5" -> 0.625. The API
 * takes a share strictly between 0 and 1, so 0, 100 and anything above -> null.
 */
export function parseCostShare(text: string): number | null {
  const pct = parseCost(text.replace(/%\s*$/, ''))
  if (pct === null || pct >= 100) return null
  return Math.round(pct * 100) / 10_000
}

/**
 * The interval ends worth printing: [lo, hi] when they differ once formatted, otherwise
 * [null, null]. All bootstrap draws agreeing (e.g. every draw stops at a guardrail) gives
 * lo = hi, and "₾1,900 to ₾1,900" says nothing the value does not.
 */
export function distinctRange(
  lo: number | null | undefined,
  hi: number | null | undefined,
  format: ValueFormatter,
): [number, number] | [null, null] {
  if (lo === null || lo === undefined || hi === null || hi === undefined) return [null, null]
  if (!Number.isFinite(lo) || !Number.isFinite(hi) || format(lo) === format(hi)) return [null, null]
  return [lo, hi]
}

/** What the profit chart draws besides the curve, clipped to the prices on its x axis. */
export interface ProfitCurveMarks {
  xMin: number
  xMax: number
  /** Prices whose expected profit is within 1% of the best; null when too narrow to see. */
  nearOptimal: [number, number] | null
  /** Where the best price falls in 95% of bootstrap draws; null when every draw agrees. */
  bestRange: [number, number] | null
  /** Some of the curve lies outside the prices seen in the data. */
  extrapolation: boolean
}

export function profitCurveMarks(result: BestPriceResult, format: ValueFormatter): ProfitCurveMarks {
  const prices = result.curve.map((p) => p.price)
  const xMin = Math.min(...prices, result.current_price)
  const xMax = Math.max(...prices, result.current_price)
  const clip = (lo: number, hi: number): [number, number] | null => {
    const a = Math.max(lo, xMin)
    const b = Math.min(hi, xMax)
    // Narrower than half a percent of the axis is a hairline: not worth a band.
    return b - a > (xMax - xMin) * 0.005 ? [a, b] : null
  }
  const [lo, hi] = distinctRange(result.recommended_range.lo, result.recommended_range.hi, format)
  return {
    xMin,
    xMax,
    nearOptimal: clip(result.near_optimal_range.min, result.near_optimal_range.max),
    bestRange: lo === null ? null : clip(lo, hi),
    extrapolation: xMin < result.observed_price_range.min || xMax > result.observed_price_range.max,
  }
}

/**
 * A near-optimal range at least this wide (relative to the best price) counts as "wide": about
 * ±10% around the best price, so a 10% pricing error costs under 1% of the profit. The same
 * threshold as the backend's `flat_profit` notice.
 */
const WIDE_SHARE = 0.2

export interface NearOptimalSummary {
  /** One plain sentence about the prices that earn within 1% of the best profit. */
  text: string
  /** The range is wide: profit is nearly flat and the exact price matters little. */
  wide: boolean
  /** Today's price is already inside the range. */
  includesCurrent: boolean
}

/**
 * The near-optimal range in words: "Any price from ₾1,355 to ₾1,367 earns within 1% of the best
 * profit." A wide range says the exact price matters little; a range that holds today's price
 * says changing it gains little.
 */
export function nearOptimalSummary(
  result: Pick<BestPriceResult, 'near_optimal_range' | 'recommended_price' | 'current_price'>,
  format: ValueFormatter,
): NearOptimalSummary {
  const { min, max } = result.near_optimal_range
  const includesCurrent = result.current_price >= min - 1e-9 && result.current_price <= max + 1e-9
  if (format(min) === format(max)) {
    return {
      text: `Profit drops quickly away from ${format(result.recommended_price)}: only prices very close to it earn within 1% of the best.`,
      wide: false,
      includesCurrent,
    }
  }
  const wide = (max - min) / Math.abs(result.recommended_price || 1) >= WIDE_SHARE
  const range = `from ${format(min)} to ${format(max)}`
  const today = includesCurrent ? ` Today's price, ${format(result.current_price)}, is already in this range.` : ''
  const text = wide
    ? `Profit is nearly flat here: any price ${range} earns within 1% of the best, so the exact price matters little.${today}`
    : `Any price ${range} earns within 1% of the best profit.${today}`
  return { text, wide, includesCurrent }
}

/** The best price equals today's once both are printed: the advice is "keep the price". */
export function keepsPrice(result: Pick<BestPriceResult, 'recommended_price' | 'current_price'>, format: ValueFormatter): boolean {
  return format(result.recommended_price) === format(result.current_price)
}
