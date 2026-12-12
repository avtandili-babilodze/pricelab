/**
 * Notice codes the backend sends, in plain English. Every Notice already carries a full sentence
 * (`message`); this table adds the short label used where a sentence does not fit (warning chips
 * in a table row) and the tone those chips take. A code that is not listed still renders: its
 * label is the code in words, its tone the level the backend gave or 'warning'.
 */
import type { Notice } from '@/api/schema.gen'

export type NoticeTone = Notice['level']

export interface NoticeCodeInfo {
  /** A short label, e.g. "At guardrail". */
  label: string
  tone: NoticeTone
}

export const NOTICE_CODES: Record<string, NoticeCodeInfo> = {
  // Dataset and inputs
  no_competitor_data: { label: 'No competitor data', tone: 'warning' },
  no_stock_data: { label: 'No stock data', tone: 'warning' },
  no_cost_data: { label: 'No cost data', tone: 'warning' },
  simulated_data: { label: 'Simulated data', tone: 'info' },
  dataset_note: { label: 'Note', tone: 'info' },
  weekly_periods: { label: 'Weekly data', tone: 'info' },
  calendar_extended: { label: 'Calendar extended', tone: 'info' },
  // Drivers and models
  drivers_not_estimable: { label: 'Not estimable', tone: 'error' },
  drivers_dropped_terms: { label: 'Terms dropped', tone: 'warning' },
  glm_fallback: { label: 'Simpler model used', tone: 'warning' },
  glm_parameter_draws_failed: { label: 'No interval draws', tone: 'warning' },
  model_not_validated: { label: 'Model not validated', tone: 'warning' },
  products_skipped: { label: 'Products skipped', tone: 'warning' },
  event_not_in_model: { label: 'Event not in model', tone: 'warning' },
  holdout_shortened: { label: 'Shorter test window', tone: 'warning' },
  extreme_discount_rate: { label: 'Extreme discount rate', tone: 'warning' },
  // Scenarios and best price
  baseline_stock_zero: { label: 'No stock left', tone: 'info' },
  stock_binds: { label: 'Stock limits sales', tone: 'info' },
  no_stock_cap: { label: 'Stock not capped', tone: 'info' },
  thin_price_support: { label: 'Few prices seen', tone: 'warning' },
  extrapolation: { label: 'Extrapolates', tone: 'warning' },
  curve_extrapolation: { label: 'Curve extrapolates', tone: 'info' },
  at_guardrail: { label: 'At guardrail', tone: 'info' },
  at_bound: { label: 'At guardrail', tone: 'info' },
  no_interior_optimum: { label: 'No interior optimum', tone: 'warning' },
  closed_form_outside_bounds: { label: 'Formula outside guardrails', tone: 'info' },
  current_below_floor: { label: 'Below margin floor', tone: 'warning' },
  current_loss: { label: 'Loss at today’s price', tone: 'warning' },
  zero_current_profit: { label: 'Zero profit today', tone: 'info' },
  baseline_profit_zero: { label: 'No profit at baseline', tone: 'info' },
  baseline_loss: { label: 'Loss at baseline', tone: 'warning' },
  flat_profit: { label: 'Profit is flat', tone: 'info' },
  near_unit_elastic: { label: 'Elasticity near −1', tone: 'warning' },
  no_cost: { label: 'No unit cost', tone: 'warning' },
  cost_from_request: { label: 'Cost entered by hand', tone: 'info' },
  cost_assumed: { label: 'Cost assumed', tone: 'info' },
  stock_from_request: { label: 'Stock entered by hand', tone: 'info' },
  list_price_raised: { label: 'List price raised', tone: 'info' },
  not_in_model: { label: 'Not in the model', tone: 'warning' },
  event_in_scenario: { label: 'Event in scenario', tone: 'info' },
  unstable_draws: { label: 'Unstable draws', tone: 'warning' },
  inelastic: { label: 'Inelastic demand', tone: 'warning' },
}

/**
 * Codes the table does not list but whose meaning is clear from their words: a warning about an
 * elasticity close to -1 (profit then barely depends on price) may arrive under any such name.
 */
const CODE_PATTERNS: { pattern: RegExp; info: NoticeCodeInfo }[] = [
  { pattern: /unit_elastic|elastic\w*(near|close)|(near|close)\w*elastic|minus_one|elasticity_near/, info: { label: 'Elasticity near −1', tone: 'warning' } },
]

/** "some_new_code" -> "Some new code": an unknown code still reads as words. */
function codeInWords(code: string): string {
  const words = code.replaceAll('_', ' ').trim()
  return words ? `${words[0]?.toUpperCase()}${words.slice(1)}` : code
}

/**
 * The label and tone of a code. The backend's level, when given, wins for codes matched only by a
 * pattern or not known at all.
 */
export function noticeInfo(code: string, level?: NoticeTone): NoticeCodeInfo {
  const known = NOTICE_CODES[code]
  if (known) return known
  const matched = CODE_PATTERNS.find(({ pattern }) => pattern.test(code))?.info
  if (matched) return { label: matched.label, tone: level ?? matched.tone }
  return { label: codeInWords(code), tone: level ?? 'warning' }
}

const TONE_ORDER: Record<NoticeTone, number> = { error: 0, warning: 1, info: 2 }

/** Errors first, then warnings, then notes; the backend's order is kept within a level. */
export function bySeverity<T extends Pick<Notice, 'level'>>(notices: readonly T[]): T[] {
  return notices
    .map((notice, index) => ({ notice, index }))
    .sort((a, b) => TONE_ORDER[a.notice.level] - TONE_ORDER[b.notice.level] || a.index - b.index)
    .map(({ notice }) => notice)
}

/**
 * Row warning codes that most rows of a table share (at least half, in a table of at least six
 * rows), most frequent first. A table shows these once above the rows and as small icons in each
 * row, so 200 rows of "Elasticity near −1" do not become a wall of chips.
 */
export function commonCodes(rows: readonly (readonly string[])[], share = 0.5, minRows = 6): { code: string; count: number }[] {
  if (rows.length < minRows) return []
  const counts = new Map<string, number>()
  for (const codes of rows) for (const code of new Set(codes)) counts.set(code, (counts.get(code) ?? 0) + 1)
  return [...counts]
    .filter(([, count]) => count >= rows.length * share)
    .sort((a, b) => b[1] - a[1])
    .map(([code, count]) => ({ code, count }))
}

/** Codes about the dataset itself (what it is), not about a missing input or a result. */
export const DATASET_DESCRIPTION_CODES: readonly string[] = ['dataset_note', 'simulated_data']
