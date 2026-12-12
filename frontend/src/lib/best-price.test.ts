import { describe, expect, it } from 'vitest'

import type { BestPriceResult } from '@/api/schema.gen'

import { distinctRange, keepsPrice, nearOptimalSummary, parseCost, parseCostShare, profitCurveMarks } from './best-price'
import { GEL, moneyFormatter } from './format'

describe('parseCost', () => {
  it('reads decimal points, decimal commas and spaces', () => {
    expect(parseCost('0.6')).toBe(0.6)
    expect(parseCost('0,60')).toBe(0.6)
    expect(parseCost(' 1 426.25 ')).toBe(1426.25)
    expect(parseCost('.5')).toBe(0.5)
  })

  it('rejects empty, zero, negative and non-numbers', () => {
    expect(parseCost('')).toBeNull()
    expect(parseCost('0')).toBeNull()
    expect(parseCost('-3')).toBeNull()
    expect(parseCost('abc')).toBeNull()
    expect(parseCost('1.2.3')).toBeNull()
  })
})

describe('distinctRange', () => {
  const gel = moneyFormatter(GEL).fmt

  it('keeps a range whose ends differ once formatted', () => {
    expect(distinctRange(1483.2, 1519.6, gel)).toEqual([1483.2, 1519.6])
  })

  it('drops a range whose ends print the same', () => {
    expect(distinctRange(1899.6, 1899.6, gel)).toEqual([null, null])
    expect(distinctRange(1899.6, 1899.8, gel)).toEqual([null, null])
  })

  it('drops a range with a missing end', () => {
    expect(distinctRange(null, 2, gel)).toEqual([null, null])
  })
})

describe('parseCostShare', () => {
  it('reads a percentage of the list price as a share', () => {
    expect(parseCostShare('60')).toBe(0.6)
    expect(parseCostShare('62,5')).toBe(0.625)
    expect(parseCostShare(' 45 % ')).toBe(0.45)
  })

  it('rejects what the API would: empty, zero, 100 and above', () => {
    expect(parseCostShare('')).toBeNull()
    expect(parseCostShare('0')).toBeNull()
    expect(parseCostShare('100')).toBeNull()
    expect(parseCostShare('140')).toBeNull()
  })
})

describe('near-optimal prices in words', () => {
  const gel = moneyFormatter(GEL).fmt
  const base = { recommended_price: 1366.86, current_price: 1139.05 }

  it('names the range in plain words', () => {
    const summary = nearOptimalSummary({ ...base, near_optimal_range: { min: 1355.47, max: 1366.86 } }, gel)
    expect(summary.text).toBe('Any price from ₾1,355 to ₾1,367 earns within 1% of the best profit.')
    expect(summary.wide).toBe(false)
  })

  it('says the exact price matters little when the range is wide, and when today is inside it', () => {
    const summary = nearOptimalSummary({ ...base, near_optimal_range: { min: 1100, max: 1450 } }, gel)
    expect(summary.wide).toBe(true)
    expect(summary.includesCurrent).toBe(true)
    expect(summary.text).toContain('the exact price matters little')
    expect(summary.text).toContain("Today's price, ₾1,139, is already in this range.")
  })

  it('handles a range of one price', () => {
    const summary = nearOptimalSummary({ ...base, near_optimal_range: { min: 1366.86, max: 1366.86 } }, gel)
    expect(summary.text).toContain('only prices very close to it')
  })

  it('works in list-price units', () => {
    const share = moneyFormatter({ priceUnit: 'share_of_list_price', currency: null }).fmt
    const summary = nearOptimalSummary({ recommended_price: 0.9, current_price: 0.85, near_optimal_range: { min: 0.78, max: 1 } }, share)
    expect(summary.text).toMatch(/^Profit is nearly flat here: any price from 0.78 to 1.00 earns within 1% of the best/)
  })

  it('knows when the advice is to keep today\'s price', () => {
    expect(keepsPrice({ recommended_price: 1139.2, current_price: 1139.05 }, gel)).toBe(true)
    expect(keepsPrice(base, gel)).toBe(false)
  })
})

describe('profit chart marks', () => {
  const result = {
    curve: [{ price: 900 }, { price: 1000 }, { price: 1100 }, { price: 1200 }],
    current_price: 1000,
    observed_price_range: { min: 950, max: 1150 },
    near_optimal_range: { min: 1080, max: 1250 },
    recommended_range: { mean: 1120, lo: 1050, hi: 1180, level: 0.95 },
  } as unknown as BestPriceResult

  it('clips the bands to the axis and flags extrapolation', () => {
    const marks = profitCurveMarks(result, moneyFormatter(GEL).fmt)
    expect(marks).toMatchObject({ xMin: 900, xMax: 1200, nearOptimal: [1080, 1200], bestRange: [1050, 1180], extrapolation: true })
  })

  it('draws no band for a range too narrow to see', () => {
    const narrow = { ...result, near_optimal_range: { min: 1100, max: 1100.5 }, recommended_range: { ...result.recommended_range, lo: 1120, hi: 1120 } }
    const marks = profitCurveMarks(narrow, moneyFormatter(GEL).fmt)
    expect(marks.nearOptimal).toBeNull()
    expect(marks.bestRange).toBeNull()
  })
})
