/**
 * Sequential colour for magnitudes in [0, 1] (heatmaps): one hue, light to dark, interpolated
 * between the steps of the reference blue ramp (dataviz palette.md, steps 100..700).
 */
const BLUE_RAMP = [
  '#cce3fd', '#b6d5f8', '#9dc8f7', '#84b9f3', '#6aabf1', '#519ced', '#338ced',
  '#257de0', '#2370cd', '#1b64be', '#1757ac', '#0f4a96', '#0e3d7e',
] as const

function hexToRgb(hex: string): [number, number, number] {
  const n = Number.parseInt(hex.slice(1), 16)
  return [(n >> 16) & 255, (n >> 8) & 255, n & 255]
}

/** Colour for t in [0, 1]; values outside are clamped. */
export function sequentialColor(t: number): string {
  const x = Math.min(1, Math.max(0, Number.isFinite(t) ? t : 0)) * (BLUE_RAMP.length - 1)
  const i = Math.min(BLUE_RAMP.length - 2, Math.floor(x))
  const f = x - i
  const a = hexToRgb(BLUE_RAMP[i] ?? BLUE_RAMP[0])
  const b = hexToRgb(BLUE_RAMP[i + 1] ?? BLUE_RAMP[0])
  const mix = a.map((c, k) => Math.round(c + (b[k]! - c) * f))
  return `rgb(${mix[0]}, ${mix[1]}, ${mix[2]})`
}

/** Text on a sequential cell: white from the step where white clears 4.5:1, ink below it. */
export function sequentialTextColor(t: number): string {
  return t >= 0.62 ? '#ffffff' : 'var(--ink)'
}

/** CSS gradient of the whole ramp, for the scale legend. */
export const SEQUENTIAL_GRADIENT = `linear-gradient(to right, ${BLUE_RAMP.join(', ')})`
