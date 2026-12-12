import { describe, expect, it } from 'vitest'

import {
  dateToMs,
  fmt,
  formatCompact,
  formatDate,
  formatGel,
  formatGelCompact,
  formatInt,
  formatInterval,
  formatNumber,
  formatPct,
  formatPValue,
  formatRange,
  formatSeconds,
  formatSignedPct,
  formatSignedPctValue,
  formatUsd,
  MISSING,
  moneyTickFormatter,
  setMoneyUnit,
  tickDigits,
} from './format'

describe('formatInterval', () => {
  it('prints the estimate and its interval in brackets', () => {
    expect(formatInterval(-2.18, -2.36, -2.01)).toBe('-2.18 (-2.36 to -2.01)')
  })

  it('applies a custom formatter to all three numbers', () => {
    expect(formatInterval(25.2, 17.9, 33, fmt.signedPct1)).toBe('+25.2% (+17.9% to +33.0%)')
    expect(formatInterval(1366.86, 1284.85, 1435.2, fmt.gel)).toBe('₾1,367 (₾1,285 to ₾1,435)')
  })

  it('drops the brackets when a bound is missing and never prints NaN', () => {
    expect(formatInterval(-0.42, null, -0.32)).toBe('-0.42')
    expect(formatInterval(null, -1, 1)).toBe(MISSING)
    expect(formatInterval(Number.NaN, -1, 1)).toBe(MISSING)
    expect(formatInterval(1, Number.POSITIVE_INFINITY, 2)).toBe('1.00')
  })

  it('formatRange gives just the bracket content', () => {
    expect(formatRange(-2.36, -2.01)).toBe('-2.36 to -2.01')
    expect(formatRange(null, 1)).toBe('')
  })
})

describe('numbers, money and shares', () => {
  it('formats lari with the lari sign and grouping', () => {
    expect(formatGel(1139.05)).toBe('₾1,139')
    expect(formatGel(883.23, 2)).toBe('₾883.23')
    expect(formatGelCompact(148_920_400)).toBe('₾148.9M')
    expect(formatGel(null)).toBe(MISSING)
  })

  it('formats shares as percentages and signed changes', () => {
    expect(formatPct(0.19)).toBe('19.0%')
    expect(formatPct(0.0668, 0)).toBe('7%')
    expect(formatSignedPctValue(-4.8)).toBe('-4.8%')
    expect(formatSignedPctValue(0)).toBe('0.0%')
    expect(formatSignedPct(0.031)).toBe('+3.1%')
  })

  it('uses compact notation only from ten thousand, in upper case', () => {
    expect(formatCompact(231_840)).toBe('231.8K')
    expect(formatCompact(9_999)).toBe('9,999')
    expect(formatCompact(2.5)).toBe('2.5')
  })

  it('formats integers, p-values, seconds and dollars', () => {
    expect(formatInt(146_000)).toBe('146,000')
    expect(formatNumber(0.1234, 3)).toBe('0.123')
    expect(formatPValue(1e-12)).toBe('<0.001')
    expect(formatPValue(0.0312)).toBe('0.031')
    expect(formatSeconds(0.4)).toBe('0.4 s')
    expect(formatSeconds(95)).toBe('1 min 35 s')
    expect(formatUsd(0.032)).toBe('$0.032')
    expect(formatUsd(1.5)).toBe('$1.50')
  })
})

describe('real-data formatting', () => {
  it('never prints a negative zero after rounding', () => {
    expect(formatNumber(-0.0004, 3)).toBe('0.000')
    expect(formatNumber(-0.0006, 3)).toBe('-0.001')
  })

  it('keeps cents on amounts below 100, so small prices stay distinct', () => {
    expect(formatGel(13.38)).toBe('₾13.38')
    expect(formatGel(0.88)).toBe('₾0.88')
    expect(formatGel(192.4)).toBe('₾192')
  })

  it('prints list-price units without a currency sign', () => {
    setMoneyUnit('list')
    try {
      expect(formatGel(0.88)).toBe('0.88')
      expect(formatGelCompact(265_200)).toBe('265.2K')
    } finally {
      setMoneyUnit('gel')
    }
    expect(formatGel(0.88)).toBe('₾0.88')
  })

  it('gives axis ticks just the decimals they need', () => {
    expect(tickDigits([0.7, 0.75, 0.8, 0.85, 0.9])).toBe(2)
    expect(tickDigits([12, 12.5, 13, 13.5, 14])).toBe(1)
    expect(tickDigits([1000, 1500, 2000])).toBe(0)
    const format = moneyTickFormatter([12, 12.5, 13])
    expect([12, 12.5, 13].map(format)).toEqual(['₾12.0', '₾12.5', '₾13.0'])
  })
})

describe('dates', () => {
  it('reads ISO dates as UTC calendar days, whatever the time zone', () => {
    expect(dateToMs('2025-12-31')).toBe(Date.UTC(2025, 11, 31))
    expect(formatDate('2025-12-31')).toBe('31 Dec 2025')
    expect(formatDate(null)).toBe(MISSING)
  })
})
