/**
 * The interval glyph: a point estimate on a whisker from the interval's low to high end, drawn
 * on a shared scale so rows can be compared. It is the visual signature of PriceLab: every
 * estimate wears its uncertainty.
 *
 *   |----●------|      lo ... estimate ... hi
 *        ◇             optional true value (simulated data)
 *   ┆                  optional reference (e.g. zero), dashed
 *   ┆▆▆▆▆●            optional bar from the reference (or 0) to the estimate, for changes
 */
import { clamp, isFiniteNumber } from '@/lib/utils'

export interface IntervalGlyphProps {
  value: number | null | undefined
  lo: number | null | undefined
  hi: number | null | undefined
  /** Shared axis range [min, max]; values outside are clamped to the edge. */
  domain: readonly [number, number]
  width?: number
  height?: number
  color?: string
  /** A reference value drawn as a dashed tick (e.g. 0 for "no effect"). */
  reference?: number | null
  /** The true value, drawn as a hollow diamond. */
  truth?: number | null
  /** Accessible description, e.g. "-2.18, 95% interval -2.36 to -2.01". */
  label?: string
  /**
   * Draw a light bar from the reference (or 0) to the estimate under the whisker. For changes:
   * the bar's length and side read at a glance even when the interval is narrow.
   */
  bar?: boolean
}

export function IntervalGlyph({
  value,
  lo,
  hi,
  domain,
  width = 120,
  height = 16,
  color = 'var(--ink-2)',
  reference = null,
  truth = null,
  label,
  bar = false,
}: IntervalGlyphProps) {
  const [min, max] = domain
  const pad = 5
  const span = max - min || 1
  const x = (v: number) => pad + (clamp(v, min, max) - min) * ((width - 2 * pad) / span)
  const mid = height / 2

  return (
    <svg
      width={width}
      height={height}
      viewBox={`0 0 ${width} ${height}`}
      role={label ? 'img' : undefined}
      aria-label={label}
      aria-hidden={label ? undefined : true}
      className="inline-block shrink-0 align-middle"
    >
      {isFiniteNumber(reference) && reference >= min && reference <= max && (
        <line
          x1={x(reference)}
          x2={x(reference)}
          y1={1}
          y2={height - 1}
          stroke="var(--chart-axis)"
          strokeWidth={1}
          strokeDasharray="2 2"
        />
      )}
      {bar && isFiniteNumber(value) && (
        <rect
          x={Math.min(x(reference ?? 0), x(value))}
          width={Math.max(1, Math.abs(x(value) - x(reference ?? 0)))}
          y={mid - height * 0.3}
          height={height * 0.6}
          rx={1.5}
          fill={color}
          fillOpacity={0.22}
        />
      )}
      {isFiniteNumber(lo) && isFiniteNumber(hi) && (
        <g stroke={color} strokeWidth={1.5} strokeLinecap="round">
          <line x1={x(lo)} x2={x(hi)} y1={mid} y2={mid} />
          <line x1={x(lo)} x2={x(lo)} y1={mid - 3.5} y2={mid + 3.5} />
          <line x1={x(hi)} x2={x(hi)} y1={mid - 3.5} y2={mid + 3.5} />
        </g>
      )}
      {isFiniteNumber(truth) && (
        <path
          d={`M ${x(truth)} ${mid - 5} L ${x(truth) + 5} ${mid} L ${x(truth)} ${mid + 5} L ${x(truth) - 5} ${mid} Z`}
          fill="var(--surface)"
          stroke="var(--ink)"
          strokeWidth={1.25}
        />
      )}
      {isFiniteNumber(value) && (
        <circle cx={x(value)} cy={mid} r={3.75} fill={color} stroke="var(--surface)" strokeWidth={1.5} />
      )}
    </svg>
  )
}
