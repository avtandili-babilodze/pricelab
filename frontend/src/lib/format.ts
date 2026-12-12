/**
 * Number and date formatting for the whole UI.
 *
 * Conventions:
 * - A missing value (null/undefined/non-finite) prints as an em dash, never as "NaN".
 * - Shares arrive as fractions (0.19) and print as percentages ("19.0%"); values that are
 *   already percentages (effect_pct = 10.58) use the `*PctValue` helpers.
 * - An estimate with an interval prints as "-2.18 (-2.36 to -2.01)": the point estimate, then
 *   the interval in brackets. Intervals are 95% unless a level says otherwise.
 * - Money follows the dataset's `price_unit` and `currency` (see `MoneyUnit`): GEL, USD, EUR and
 *   GBP print their sign before the number (₾1,139, $1,139), any other code after it (1,139 AMD),
 *   an unknown currency nothing. Data with only price ratios (list price = 1) prints plain
 *   numbers. Amounts below 100 keep cents.
 * - Rounding never prints a negative zero ("-0.000" becomes "0.000").
 * - Dates are ISO strings ("2025-12-31") interpreted as calendar days in UTC, so a date never
 *   shifts with the viewer's time zone.
 */

export const MISSING = '—'

const LOCALE = 'en-GB'
/** Compact notation reads 231.8K / 148.9M in en-US (en-GB would print lower-case k and m). */
const COMPACT_LOCALE = 'en-US'

type Maybe = number | null | undefined

function ok(x: Maybe): x is number {
  return typeof x === 'number' && Number.isFinite(x)
}

const numberFormats = new Map<string, Intl.NumberFormat>()

/** Cached Intl.NumberFormat: formatters are expensive to build and charts format thousands of ticks. */
function nf(options: Intl.NumberFormatOptions): Intl.NumberFormat {
  const key = JSON.stringify(options)
  let format = numberFormats.get(key)
  if (!format) {
    format = new Intl.NumberFormat(options.notation === 'compact' ? COMPACT_LOCALE : LOCALE, options)
    numberFormats.set(key, format)
  }
  return format
}

/** Fixed number of decimals: formatNumber(1234.5, 1) -> "1,234.5"; -0.0004 at 3 digits -> "0.000". */
export function formatNumber(value: Maybe, digits = 0): string {
  if (!ok(value)) return MISSING
  return nf({ minimumFractionDigits: digits, maximumFractionDigits: digits, signDisplay: 'negative' }).format(value)
}

/**
 * The fewest decimals (up to 4) that print every tick exactly: [0.8, 0.85, 0.9] -> 2,
 * [1000, 1500] -> 0. Axis labels then never repeat ("₾13, ₾13") or carry needless zeros.
 */
export function tickDigits(ticks: readonly number[]): number {
  for (let digits = 0; digits < 4; digits += 1) {
    const scale = 10 ** digits
    if (ticks.every((t) => Math.abs(t * scale - Math.round(t * scale)) < 1e-6 * Math.max(1, Math.abs(t * scale)))) return digits
  }
  return 4
}

/** Whole number with grouping: 146000 -> "146,000". */
export function formatInt(value: Maybe): string {
  return formatNumber(value === null || value === undefined ? value : Math.round(value), 0)
}

/** Compact magnitude for tiles and axes: 231840 -> "231.8K", 148920400 -> "148.9M". */
export function formatCompact(value: Maybe, digits = 1): string {
  if (!ok(value)) return MISSING
  if (Math.abs(value) < 10_000) return formatNumber(value, Math.abs(value) < 10 && value % 1 ? 1 : 0)
  return nf({ notation: 'compact', maximumFractionDigits: digits }).format(value)
}

/** Signed number: +0.31 / -0.02 (zero prints unsigned). */
export function formatSigned(value: Maybe, digits = 2): string {
  if (!ok(value)) return MISSING
  return nf({
    minimumFractionDigits: digits,
    maximumFractionDigits: digits,
    signDisplay: 'exceptZero',
  }).format(value)
}

/**
 * What prices and costs are measured in, as the dataset says (`price_unit`, `currency`):
 * money in a currency (an ISO code such as "GEL", or null when unknown), or shares of the list
 * price (data that only has price ratios: price 0.88 = 12% off a list price of 1).
 */
export interface MoneyUnit {
  priceUnit: 'currency' | 'share_of_list_price'
  currency: string | null
}

/** Signs printed before the number; any other code prints after it ("1,139 AMD"). */
const CURRENCIES: Record<string, { sign: string; name: string }> = {
  GEL: { sign: '₾', name: 'lari' },
  USD: { sign: '$', name: 'US dollars' },
  EUR: { sign: '€', name: 'euros' },
  GBP: { sign: '£', name: 'pounds' },
}

/** Where the unit goes around a number: a sign before it, a code after it, or nothing. */
export function moneyAffix(unit: MoneyUnit): { prefix: string | null; suffix: string | null } {
  if (unit.priceUnit !== 'currency' || !unit.currency) return { prefix: null, suffix: null }
  const code = unit.currency.toUpperCase()
  const known = CURRENCIES[code]
  return known ? { prefix: known.sign, suffix: null } : { prefix: null, suffix: code }
}

/** How the unit reads in a sentence ("in lari"): lari, US dollars, AMD, list-price units. */
export function moneyName(unit: MoneyUnit): string {
  if (unit.priceUnit === 'share_of_list_price') return 'list-price units'
  if (!unit.currency) return 'the data’s currency'
  const code = unit.currency.toUpperCase()
  return CURRENCIES[code]?.name ?? code
}

/** Puts the unit around an already formatted number, after its minus or plus sign. */
function withUnit(text: string, unit: MoneyUnit): string {
  const { prefix, suffix } = moneyAffix(unit)
  if (suffix) return `${text}\u00a0${suffix}`
  if (!prefix) return text
  const sign = text[0] === '-' || text[0] === '+' ? text[0] : ''
  return `${sign}${prefix}${text.slice(sign.length)}`
}

/** Whole units from 100 up; cents below, where rounding to a whole unit would hide the price. */
function moneyDigits(value: number): number {
  return Math.abs(value) >= 100 ? 0 : 2
}

/**
 * One number of decimals for amounts printed together (an estimate and its interval), so they
 * never mix: "+₾47 to +₾192", not "+₾46.52 to +₾192". Whole units when the largest is 100 or more.
 */
export function moneyDigitsFor(...values: Maybe[]): number {
  const sizes = values.filter(ok).map(Math.abs)
  return sizes.length > 0 ? moneyDigits(Math.max(...sizes)) : 2
}

/**
 * A money amount in the dataset's unit: 1139.05 -> "₾1,139", "$1,139", "1,139 AMD" (codes
 * without a sign go after the number), "1,139" (unknown currency); 13.38 -> "₾13.38". Shares of
 * the list price print as plain numbers: 0.88 -> "0.88". `digits` overrides the cents rule.
 */
export function formatMoney(value: Maybe, unit: MoneyUnit, digits?: number): string {
  if (!ok(value)) return MISSING
  return withUnit(formatNumber(value, digits ?? moneyDigits(value)), unit)
}

/** A signed money change: 1008.5 -> "+₾1,009", -12.5 -> "-₾12.50", 0 -> "₾0". */
export function formatSignedMoney(value: Maybe, unit: MoneyUnit, digits?: number): string {
  if (!ok(value)) return MISSING
  return withUnit(formatSigned(value, digits ?? moneyDigits(value)), unit)
}

/** A large money amount: 148920400 -> "₾148.9M" (or "148.9M" in list-price units). */
export function formatMoneyCompact(value: Maybe, unit: MoneyUnit): string {
  if (!ok(value)) return MISSING
  if (Math.abs(value) < 10_000) return formatMoney(value, unit)
  return withUnit(formatCompact(value), unit)
}

/** A tick formatter for a money axis: as many decimals as the ticks need, and no more. */
export function moneyTickFormatter(ticks: readonly number[], unit: MoneyUnit): ValueFormatter {
  const digits = tickDigits(ticks)
  return (v: number) => formatMoney(v, unit, digits)
}

/** Every money formatter bound to one unit, for the pages of one dataset (see `useMoney`). */
export interface Money {
  readonly unit: MoneyUnit
  /** Amounts are shares of the list price (list price = 1), not money. */
  readonly isShare: boolean
  /** The sign typed before an amount ("₾"), or the code after it ("AMD"); null when none. */
  readonly prefix: string | null
  readonly suffix: string | null
  /** The unit in a sentence: "lari", "US dollars", "AMD", "list-price units". */
  readonly name: string
  format: (value: Maybe, digits?: number) => string
  /** Decimals shared by amounts printed together (see `moneyDigitsFor`). */
  digitsFor: (...values: Maybe[]) => number
  /** `format` with one argument: a stable ValueFormatter for intervals, tables and charts. */
  fmt: ValueFormatter
  signed: (value: Maybe, digits?: number) => string
  compact: (value: Maybe) => string
  ticks: (ticks: readonly number[]) => ValueFormatter
}

const moneys = new Map<string, Money>()

/** The (cached, so referentially stable) money formatters for a unit. */
export function moneyFormatter(unit: MoneyUnit): Money {
  const key = `${unit.priceUnit}:${unit.currency ?? ''}`
  let money = moneys.get(key)
  if (!money) {
    const fixed: MoneyUnit = { priceUnit: unit.priceUnit, currency: unit.currency }
    money = {
      unit: fixed,
      isShare: fixed.priceUnit === 'share_of_list_price',
      ...moneyAffix(fixed),
      name: moneyName(fixed),
      format: (value, digits) => formatMoney(value, fixed, digits),
      digitsFor: moneyDigitsFor,
      fmt: (value) => formatMoney(value, fixed),
      signed: (value, digits) => formatSignedMoney(value, fixed, digits),
      compact: (value) => formatMoneyCompact(value, fixed),
      ticks: (ticks) => moneyTickFormatter(ticks, fixed),
    }
    moneys.set(key, money)
  }
  return money
}

/** Lari: the simulator's currency, and the default where no dataset is open. */
export const GEL: MoneyUnit = { priceUnit: 'currency', currency: 'GEL' }

/** Plain numbers on an axis, with just the decimals the ticks need: -3, -2.5 -> "-3.0", "-2.5". */
export function numberTickFormatter(ticks: readonly number[]): ValueFormatter {
  const digits = tickDigits(ticks)
  return (v: number) => formatNumber(v, digits)
}

/**
 * Axis ticks for shares shown in percentage points: [-0.1, 0, 0.1, 0.2] -> "-10 pp", "0",
 * "+10 pp", "+20 pp" (decimals only when the ticks need them).
 */
export function ppTickFormatter(ticks: readonly number[]): ValueFormatter {
  const digits = tickDigits(ticks.map((t) => t * 100))
  return (v: number) => (Math.abs(v * 100) < 1e-9 ? '0' : `${formatSigned(v * 100, digits)} pp`)
}

/** US dollars for AI costs; small amounts keep three decimals: 0.032 -> "$0.032". */
export function formatUsd(value: Maybe): string {
  if (!ok(value)) return MISSING
  const digits = Math.abs(value) < 1 ? 3 : 2
  return nf({
    style: 'currency',
    currency: 'USD',
    currencyDisplay: 'narrowSymbol',
    minimumFractionDigits: digits,
    maximumFractionDigits: digits,
  }).format(value)
}

/** A share (fraction) as a percentage: 0.19 -> "19.0%". */
export function formatPct(share: Maybe, digits = 1): string {
  if (!ok(share)) return MISSING
  return `${formatNumber(share * 100, digits)}%`
}

/** A value already in percent: 10.58 -> "10.6%". */
export function formatPctValue(pct: Maybe, digits = 1): string {
  if (!ok(pct)) return MISSING
  return `${formatNumber(pct, digits)}%`
}

/** A signed percent change already in percent: 25.2 -> "+25.2%", -4.8 -> "-4.8%". */
export function formatSignedPctValue(pct: Maybe, digits = 1): string {
  if (!ok(pct)) return MISSING
  return `${formatSigned(pct, digits)}%`
}

/** A signed share as a percent change: 0.252 -> "+25.2%". */
export function formatSignedPct(share: Maybe, digits = 1): string {
  return formatSignedPctValue(ok(share) ? share * 100 : share, digits)
}

export type ValueFormatter = (value: number) => string

/** Ready-made formatters for charts and interval text (stable references, defined once). */
export const fmt = {
  units1: (v: number) => formatNumber(v, 1),
  num2: (v: number) => formatNumber(v, 2),
  num3: (v: number) => formatNumber(v, 3),
  pct0: (v: number) => formatPct(v, 0),
  signedPct0: (v: number) => formatSignedPctValue(v, 0),
  signedPct1: (v: number) => formatSignedPctValue(v, 1),
} satisfies Record<string, ValueFormatter>

/**
 * Point estimate with its interval: formatInterval(-2.18, -2.36, -2.01) -> "-2.18 (-2.36 to -2.01)".
 * Without bounds it prints the estimate alone; a custom formatter applies to all three numbers.
 */
export function formatInterval(
  estimate: Maybe,
  lo: Maybe,
  hi: Maybe,
  format: ValueFormatter | number = 2,
): string {
  const show: ValueFormatter = typeof format === 'number' ? (v) => formatNumber(v, format) : format
  if (!ok(estimate)) return MISSING
  if (!ok(lo) || !ok(hi)) return show(estimate)
  return `${show(estimate)} (${show(lo)} to ${show(hi)})`
}

/** Just the bracketed range: "(-2.36 to -2.01)"; empty when a bound is missing. */
export function formatRange(lo: Maybe, hi: Maybe, format: ValueFormatter | number = 2): string {
  const show: ValueFormatter = typeof format === 'number' ? (v) => formatNumber(v, format) : format
  if (!ok(lo) || !ok(hi)) return ''
  return `${show(lo)} to ${show(hi)}`
}

/** p-values: tiny values print as "<0.001" rather than in scientific notation. */
export function formatPValue(p: Maybe): string {
  if (!ok(p)) return MISSING
  if (p < 0.001) return '<0.001'
  return formatNumber(p, 3)
}

/** Seconds of compute time: 0.4 -> "0.4 s", 95 -> "1 min 35 s". */
export function formatSeconds(seconds: Maybe): string {
  if (!ok(seconds)) return MISSING
  if (seconds < 60) return `${formatNumber(seconds, seconds < 10 ? 1 : 0)} s`
  const minutes = Math.floor(seconds / 60)
  return `${minutes} min ${Math.round(seconds - minutes * 60)} s`
}

// ---------------------------------------------------------------------------------------------
// Dates

const dateFormats = new Map<string, Intl.DateTimeFormat>()

function df(options: Intl.DateTimeFormatOptions): Intl.DateTimeFormat {
  const key = JSON.stringify(options)
  let format = dateFormats.get(key)
  if (!format) {
    format = new Intl.DateTimeFormat(LOCALE, options)
    dateFormats.set(key, format)
  }
  return format
}

/** Milliseconds since the epoch for an ISO date ("2025-12-31" is midnight UTC). */
export function dateToMs(iso: string): number {
  return Date.parse(iso.length === 10 ? `${iso}T00:00:00Z` : iso)
}

export const DAY_MS = 86_400_000

/** "2025-12-31" -> "31 Dec 2025". Accepts ISO dates, ISO timestamps or epoch milliseconds. */
export function formatDate(value: string | number | null | undefined): string {
  if (value === null || value === undefined) return MISSING
  const ms = typeof value === 'number' ? value : dateToMs(value)
  if (!Number.isFinite(ms)) return MISSING
  return df({ day: 'numeric', month: 'short', year: 'numeric', timeZone: 'UTC' }).format(ms)
}

/** "2025-12-31" -> "31 Dec" (axis ticks inside one year). */
export function formatDayMonth(value: string | number): string {
  const ms = typeof value === 'number' ? value : dateToMs(value)
  return df({ day: 'numeric', month: 'short', timeZone: 'UTC' }).format(ms)
}

/** "2025-12-31" -> "Dec 2025" (axis ticks across years). */
export function formatMonthYear(value: string | number): string {
  const ms = typeof value === 'number' ? value : dateToMs(value)
  return df({ month: 'short', year: 'numeric', timeZone: 'UTC' }).format(ms)
}

/** ISO timestamp in the viewer's time zone: "12 Dec 2026, 09:30". */
export function formatDateTime(iso: string | null | undefined): string {
  if (!iso) return MISSING
  const ms = Date.parse(iso)
  if (!Number.isFinite(ms)) return MISSING
  return df({ day: 'numeric', month: 'short', year: 'numeric', hour: '2-digit', minute: '2-digit' }).format(ms)
}

/** Inclusive date span: "1 Jan 2024 to 30 Dec 2025". */
export function formatDateRange(start: string | null | undefined, end: string | null | undefined): string {
  if (!start || !end) return MISSING
  return `${formatDate(start)} to ${formatDate(end)}`
}
