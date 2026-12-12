/**
 * Small pure helpers for the Best price page: reading a typed unit cost and deciding whether a
 * range is worth printing.
 */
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
