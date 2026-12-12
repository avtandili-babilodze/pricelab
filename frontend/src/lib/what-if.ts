/**
 * Pure helpers for the What-if controls: slider steps that suit the price's size (a list price
 * of 1.00 needs cents, one of 2,000 lari does not), slider bounds on that step grid, and reading
 * a number the user typed.
 */

/** Slider step for a price of this size: 0.01 under 10, 0.1 under 100, 1 under 1,000, else 5. */
export function priceStep(price: number): number {
  const size = Math.abs(price)
  if (size >= 1000) return 5
  if (size >= 100) return 1
  if (size >= 10) return 0.1
  return 0.01
}

/** Decimals a step needs: 0.01 -> 2, 0.1 -> 1, 5 -> 0. */
function stepDigits(step: number): number {
  return step >= 1 ? 0 : Math.ceil(-Math.log10(step) - 1e-9)
}

/** Round down to the step grid, without float dust (0.6000000001). */
export function snapDown(value: number, step: number): number {
  return Number((Math.floor(value / step + 1e-9) * step).toFixed(stepDigits(step)))
}

/** Round up to the step grid. */
export function snapUp(value: number, step: number): number {
  return Number((Math.ceil(value / step - 1e-9) * step).toFixed(stepDigits(step)))
}

/**
 * A typed number: "1450", " 0,6 " (decimal comma) -> the number; "" -> null; anything that is not
 * a finite number -> undefined (keep the draft, commit nothing).
 */
export function parseTypedNumber(text: string): number | null | undefined {
  const trimmed = text.trim().replace(',', '.')
  if (trimmed === '') return null
  if (!/^[-+]?(\d+\.?\d*|\.\d+)$/.test(trimmed)) return undefined
  const value = Number(trimmed)
  return Number.isFinite(value) ? value : undefined
}
