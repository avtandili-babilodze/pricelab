import { describe, expect, it } from 'vitest'

import {
  dateToMs,
  fmt,
  formatCompact,
  formatDate,
  formatInt,
  formatInterval,
  formatMoney,
  formatMoneyCompact,
  formatNumber,
  formatPct,
  formatPValue,
  formatRange,
  formatSeconds,
  formatSignedMoney,
  formatSignedPct,
  formatSignedPctValue,
  formatUsd,
  GEL,
  MISSING,
  moneyFormatter,
  moneyName,
  moneyTickFormatter,
  numberTickFormatter,
  ppTickFormatter,
  tickDigits,
  type MoneyUnit,
} from './format'

const USD: MoneyUnit = { priceUnit: 'currency', currency: 'USD' }
const EUR: MoneyUnit = { priceUnit: 'currency', currency: 'EUR' }
const GBP: MoneyUnit = { priceUnit: 'currency', currency: 'GBP' }
const AMD: MoneyUnit = { priceUnit: 'currency', currency: 'AMD' }
const UNKNOWN: MoneyUnit = { priceUnit: 'currency', currency: null }
const SHARE: MoneyUnit = { priceUnit: 'share_of_list_price', currency: null }
const gel = moneyFormatter(GEL).fmt

describe('formatInterval', () => {
  it('prints the estimate and its interval in brackets', () => {
    expect(formatInterval(-2.18, -2.36, -2.01)).toBe('-2.18 (-2.36 to -2.01)')
  })

  it('applies a custom formatter to all three numbers', () => {
    expect(formatInterval(25.2, 17.9, 33, fmt.signedPct1)).toBe('+25.2% (+17.9% to +33.0%)')
    expect(formatInterval(1366.86, 1284.85, 1435.2, gel)).toBe('₾1,367 (₾1,285 to ₾1,435)')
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
    expect(formatMoney(1139.05, GEL)).toBe('₾1,139')
    expect(formatMoney(883.23, GEL, 2)).toBe('₾883.23')
    expect(formatMoneyCompact(148_920_400, GEL)).toBe('₾148.9M')
    expect(formatMoney(null, GEL)).toBe(MISSING)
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
    expect(formatMoney(13.38, GEL)).toBe('₾13.38')
    expect(formatMoney(0.88, GEL)).toBe('₾0.88')
    expect(formatMoney(192.4, GEL)).toBe('₾192')
  })

  it('gives axis ticks just the decimals they need', () => {
    expect(tickDigits([0.7, 0.75, 0.8, 0.85, 0.9])).toBe(2)
    expect(tickDigits([12, 12.5, 13, 13.5, 14])).toBe(1)
    expect(tickDigits([1000, 1500, 2000])).toBe(0)
    const format = moneyTickFormatter([12, 12.5, 13], GEL)
    expect([12, 12.5, 13].map(format)).toEqual(['₾12.0', '₾12.5', '₾13.0'])
    expect([-3, -2.5, -2].map(numberTickFormatter([-3, -2.5, -2]))).toEqual(['-3.0', '-2.5', '-2.0'])
  })

  it('labels percentage-point axes with a unit and no needless decimals', () => {
    const ticks = [-0.1, 0, 0.1, 0.2]
    expect(ticks.map(ppTickFormatter(ticks))).toEqual(['-10 pp', '0', '+10 pp', '+20 pp'])
    const fine = [0, 0.025, 0.05]
    expect(fine.map(ppTickFormatter(fine))).toEqual(['0', '+2.5 pp', '+5.0 pp'])
  })
})

describe('money by price unit and currency', () => {
  it('puts the sign of GEL, USD, EUR and GBP before the number', () => {
    expect(formatMoney(1139.05, USD)).toBe('$1,139')
    expect(formatMoney(13.38, EUR)).toBe('€13.38')
    expect(formatMoney(1139.05, GBP)).toBe('£1,139')
    expect(formatMoney(-12.5, GEL)).toBe('-₾12.50')
    expect(formatMoneyCompact(148_920_400, USD)).toBe('$148.9M')
  })

  it('puts any other ISO code after the number', () => {
    expect(formatMoney(1139.05, AMD)).toBe('1,139\u00a0AMD')
    expect(formatMoneyCompact(265_200, AMD)).toBe('265.2K\u00a0AMD')
    expect(formatMoney(1139.05, { priceUnit: 'currency', currency: 'try' })).toBe('1,139\u00a0TRY')
  })

  it('prints no sign when the currency is unknown', () => {
    expect(formatMoney(1139.05, UNKNOWN)).toBe('1,139')
    expect(formatMoney(13.38, UNKNOWN)).toBe('13.38')
  })

  it('prints shares of the list price as plain numbers, whatever the currency field says', () => {
    expect(formatMoney(0.88, SHARE)).toBe('0.88')
    expect(formatMoneyCompact(265_200, SHARE)).toBe('265.2K')
    expect(formatMoney(0.88, { priceUnit: 'share_of_list_price', currency: 'GEL' })).toBe('0.88')
  })

  it('gives amounts printed together one number of decimals', () => {
    const money = moneyFormatter(GEL)
    const digits = money.digitsFor(123.4, 46.52, 192.1)
    expect([46.52, 192.1].map((v) => money.signed(v, digits))).toEqual(['+₾47', '+₾192'])
    expect(money.digitsFor(12.5, 46.52)).toBe(2)
    expect(money.digitsFor(null)).toBe(2)
  })

  it('signs a change after the plus or minus', () => {
    expect(formatSignedMoney(1008.52, GEL)).toBe('+₾1,009')
    expect(formatSignedMoney(-12.5, USD)).toBe('-$12.50')
    expect(formatSignedMoney(0, GEL)).toBe('₾0.00')
    expect(formatSignedMoney(250, AMD)).toBe('+250\u00a0AMD')
  })

  it('names the unit for sentences and inputs', () => {
    expect(moneyName(GEL)).toBe('lari')
    expect(moneyName(USD)).toBe('US dollars')
    expect(moneyName(AMD)).toBe('AMD')
    expect(moneyName(SHARE)).toBe('list-price units')
    expect(moneyFormatter(GEL)).toMatchObject({ prefix: '₾', suffix: null, isShare: false })
    expect(moneyFormatter(AMD)).toMatchObject({ prefix: null, suffix: 'AMD' })
    expect(moneyFormatter(SHARE)).toMatchObject({ prefix: null, suffix: null, isShare: true })
  })

  it('returns the same formatters for the same unit, so references stay stable', () => {
    expect(moneyFormatter({ ...USD })).toBe(moneyFormatter(USD))
    expect(moneyFormatter(USD).fmt).toBe(moneyFormatter({ priceUnit: 'currency', currency: 'USD' }).fmt)
    expect([1139.05, 13.38].map(moneyFormatter(USD).fmt)).toEqual(['$1,139', '$13.38'])
  })
})

describe('dates', () => {
  it('reads ISO dates as UTC calendar days, whatever the time zone', () => {
    expect(dateToMs('2025-12-31')).toBe(Date.UTC(2025, 11, 31))
    expect(formatDate('2025-12-31')).toBe('31 Dec 2025')
    expect(formatDate(null)).toBe(MISSING)
  })
})
