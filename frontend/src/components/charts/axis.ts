/** Shared Recharts axis and grid styling: hairline, recessive, tabular tick labels. */
export const AXIS_TICK = { fill: 'var(--muted-ink)', fontSize: 11 } as const
export const AXIS_LINE = { stroke: 'var(--chart-axis)' } as const
export const GRID_STROKE = 'var(--chart-grid)'
export const CHART_MARGIN = { top: 8, right: 16, bottom: 4, left: 4 } as const

/** Evenly spaced "nice" ticks (1, 2, 2.5, 5 x 10^k) covering [min, max]. */
export function niceTicks(min: number, max: number, count = 5): number[] {
  if (!Number.isFinite(min) || !Number.isFinite(max) || min === max) return [min]
  const raw = (max - min) / Math.max(1, count - 1)
  const magnitude = 10 ** Math.floor(Math.log10(raw))
  const step = [1, 2, 2.5, 5, 10].map((m) => m * magnitude).find((s) => s >= raw) ?? 10 * magnitude
  const start = Math.ceil(min / step - 1e-9) * step
  const ticks: number[] = []
  for (let t = start; t <= max + step * 1e-9; t += step) ticks.push(Number(t.toPrecision(12)))
  return ticks
}

/**
 * Nice ticks that enclose [min, max]: the first tick is at or below min and the last at or above
 * max, so a domain set from them never clips the data.
 */
export function niceScale(min: number, max: number, count = 5): number[] {
  if (!Number.isFinite(min) || !Number.isFinite(max)) return [0, 1]
  if (min === max) return niceScale(min - 1, max + 1, count)
  const raw = (max - min) / Math.max(1, count - 1)
  const magnitude = 10 ** Math.floor(Math.log10(raw))
  const step = [1, 2, 2.5, 5, 10].map((m) => m * magnitude).find((s) => s >= raw) ?? 10 * magnitude
  const first = Math.floor(min / step + 1e-9) * step
  const ticks: number[] = []
  for (let t = first; t < max + step - step * 1e-9; t += step) ticks.push(Number(t.toPrecision(12)))
  return ticks
}

/** UTC month starts between two epoch-ms instants, thinned to at most `max` ticks. */
export function monthTicks(startMs: number, endMs: number, max = 8): number[] {
  const ticks: number[] = []
  const d = new Date(startMs)
  let year = d.getUTCFullYear()
  let month = d.getUTCMonth() + (d.getUTCDate() > 1 ? 1 : 0)
  for (;;) {
    const ms = Date.UTC(year + Math.floor(month / 12), month % 12, 1)
    if (ms > endMs) break
    ticks.push(ms)
    month += 1
    if (month >= 12 * 50) break
  }
  const stride = Math.max(1, Math.ceil(ticks.length / max))
  return ticks.filter((_, i) => i % stride === 0)
}
