/**
 * Forest plot: one row per parameter (e.g. a category's elasticity), one dot per model with a
 * horizontal whisker for its 95% interval, a hollow diamond for the true value when it is known,
 * and a dashed reference line (e.g. 0 = no effect, or -1 = unit elastic).
 *
 * Reading it: an interval that does not cross the reference line is "significantly" different
 * from it at the 5% level; a diamond inside a whisker means that interval covered the truth.
 *
 * Built on a Recharts ScatterChart with a numeric y axis: row r sits at y = r, and the models
 * of a row are spread a little around it so their whiskers never overlap. Whiskers are drawn as
 * line segments in data coordinates; the estimate column on the right is plain HTML aligned to
 * the same rows.
 */
import {
  CartesianGrid,
  ReferenceArea,
  ReferenceLine,
  ResponsiveContainer,
  Scatter,
  ScatterChart,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts'
import type { TooltipContentProps, YAxisTickContentProps } from 'recharts'

import { formatInterval, type ValueFormatter } from '@/lib/format'
import { isFiniteNumber } from '@/lib/utils'

import { AXIS_LINE, AXIS_TICK, GRID_STROKE, niceScale } from './axis'
import { wrapLabel } from './rows'
import { TooltipCard } from './ChartTooltip'

export interface ForestRow {
  key: string
  label: string
}

export interface ForestSeries {
  key: string
  label: string
  color: string
}

export interface ForestPoint {
  row: string
  series: string
  estimate: number
  lo: number | null
  hi: number | null
}

export interface ForestPlotProps {
  rows: readonly ForestRow[]
  series: readonly ForestSeries[]
  points: readonly ForestPoint[]
  truths?: ReadonlyMap<string, number>
  reference?: { value: number; label: string } | null
  format: ValueFormatter
  /** Axis tick labels from the ticks (e.g. just the decimals they need, or a unit); default `format`. */
  tickFormat?: (ticks: readonly number[]) => ValueFormatter
  /** Series whose estimate and interval are printed at the right edge of each row. */
  labelSeries?: string
  axisLabel?: string
  labelWidth?: number
}

interface Datum {
  x: number
  y: number
  point: ForestPoint
  rowLabel: string
  seriesLabel: string
  color: string
}

interface TruthDatum {
  x: number
  y: number
  rowLabel: string
  truth: true
}

const ROW_SPREAD = 0.5
const MARGIN = { top: 22, right: 20, bottom: 24, left: 0 }
const X_AXIS_HEIGHT = 30
const VALUE_COLUMN_WIDTH = 150
const CAP = 0.075

function seriesOffset(index: number, count: number): number {
  if (count <= 1) return 0
  return -ROW_SPREAD / 2 + (index * ROW_SPREAD) / (count - 1)
}

const LABEL_LINE_HEIGHT = 13.5

/** A y-axis row label on up to two lines, with the full text as a hover title. */
function RowLabelTick({ x, y, label, maxChars }: Pick<YAxisTickContentProps, 'x' | 'y'> & { label: string; maxChars: number }) {
  const lines = wrapLabel(label, maxChars)
  const top = Number(y) - ((lines.length - 1) * LABEL_LINE_HEIGHT) / 2
  return (
    <text x={Number(x)} y={top} textAnchor="end" dominantBaseline="central" fill="var(--ink-2)" fontSize={12}>
      <title>{label}</title>
      {lines.map((line, i) => (
        <tspan key={line} x={Number(x)} dy={i === 0 ? 0 : LABEL_LINE_HEIGHT}>
          {line}
        </tspan>
      ))}
    </text>
  )
}

export function ForestPlot({
  rows,
  series,
  points,
  truths,
  reference,
  format,
  tickFormat,
  labelSeries,
  axisLabel,
  labelWidth = 180,
}: ForestPlotProps) {
  const rowIndex = new Map(rows.map((row, i) => [row.key, i]))
  const rowLabel = new Map(rows.map((row) => [row.key, row.label]))

  const data: Datum[] = series.flatMap((s, sIndex) =>
    points
      .filter((p) => p.series === s.key && rowIndex.has(p.row) && isFiniteNumber(p.estimate))
      .map((p) => ({
        x: p.estimate,
        y: (rowIndex.get(p.row) ?? 0) + seriesOffset(sIndex, series.length),
        point: p,
        rowLabel: rowLabel.get(p.row) ?? p.row,
        seriesLabel: s.label,
        color: s.color,
      })),
  )

  const truthData: TruthDatum[] = []
  for (const [row, value] of truths ?? []) {
    const index = rowIndex.get(row)
    if (index !== undefined && isFiniteNumber(value)) {
      truthData.push({ x: value, y: index, rowLabel: rowLabel.get(row) ?? row, truth: true })
    }
  }

  const extent = [
    ...data.flatMap((d) => [d.x, d.point.lo, d.point.hi]),
    ...truthData.map((t) => t.x),
    ...(reference ? [reference.value] : []),
  ].filter(isFiniteNumber)
  const ticks = niceScale(Math.min(...extent), Math.max(...extent), 6)
  const domain: [number, number] = [ticks[0] ?? 0, ticks.at(-1) ?? 1]
  const tickLabel = tickFormat ? tickFormat(ticks) : format

  // Keep the reference label inside the plot when the line sits near an edge.
  const refShare = reference ? (reference.value - domain[0]) / (domain[1] - domain[0] || 1) : 0.5
  const refPosition = refShare > 0.8 ? 'insideTopRight' : refShare < 0.2 ? 'insideTopLeft' : 'top'

  const rowHeight = Math.max(36, 12 * series.length + 20)
  const plotHeight = rows.length * rowHeight
  const height = plotHeight + MARGIN.top + MARGIN.bottom + X_AXIS_HEIGHT
  const yDomain: [number, number] = [-0.5, rows.length - 0.5]

  const labelled = labelSeries ? points.filter((p) => p.series === labelSeries) : []
  const valueByRow = new Map(labelled.map((p) => [p.row, formatInterval(p.estimate, p.lo, p.hi, format)]))
  const labelColor = series.find((s) => s.key === labelSeries)?.color

  return (
    <div className="flex w-full items-start">
      <div style={{ height }} className="min-w-0 flex-1">
        <ResponsiveContainer width="100%" height="100%">
          <ScatterChart margin={MARGIN}>
            {rows.map((row, i) =>
              i % 2 === 1 ? (
                <ReferenceArea
                  key={`band-${row.key}`}
                  y1={i - 0.5}
                  y2={i + 0.5}
                  fill="var(--paper)"
                  fillOpacity={0.8}
                  stroke="none"
                  ifOverflow="hidden"
                />
              ) : null,
            )}
            <CartesianGrid horizontal={false} stroke={GRID_STROKE} />
            <XAxis
              type="number"
              dataKey="x"
              domain={domain}
              ticks={ticks}
              tickFormatter={(v: number) => tickLabel(v)}
              tick={AXIS_TICK}
              axisLine={AXIS_LINE}
              tickLine={false}
              height={X_AXIS_HEIGHT}
              label={
                axisLabel
                  ? { value: axisLabel, position: 'insideBottom', offset: -18, fill: 'var(--muted-ink)', fontSize: 11 }
                  : undefined
              }
            />
            <YAxis
              type="number"
              dataKey="y"
              domain={yDomain}
              ticks={rows.map((_, i) => i)}
              reversed
              interval={0}
              width={labelWidth}
              tickLine={false}
              axisLine={false}
              tick={(props: YAxisTickContentProps) => (
                <RowLabelTick
                  x={props.x}
                  y={props.y}
                  label={rows[Number(props.payload.value)]?.label ?? ''}
                  maxChars={Math.floor((labelWidth - 8) / 6.2)}
                />
              )}
            />
            {reference && (
              <ReferenceLine
                x={reference.value}
                stroke="var(--muted-ink)"
                strokeWidth={1.5}
                strokeDasharray="6 4"
                label={{
                  value: reference.label,
                  position: refPosition,
                  fill: 'var(--muted-ink)',
                  fontSize: 11,
                  offset: refPosition === 'top' ? 8 : -14,
                }}
              />
            )}
            {data.flatMap((d) => {
              const { lo, hi } = d.point
              if (!isFiniteNumber(lo) || !isFiniteNumber(hi)) return []
              const key = `${d.point.row}-${d.point.series}`
              const common = { stroke: d.color, strokeWidth: 1.75, ifOverflow: 'hidden' as const }
              return [
                <ReferenceLine key={`w-${key}`} segment={[{ x: lo, y: d.y }, { x: hi, y: d.y }]} {...common} />,
                <ReferenceLine key={`l-${key}`} segment={[{ x: lo, y: d.y - CAP }, { x: lo, y: d.y + CAP }]} {...common} />,
                <ReferenceLine key={`h-${key}`} segment={[{ x: hi, y: d.y - CAP }, { x: hi, y: d.y + CAP }]} {...common} />,
              ]
            })}
            <Tooltip
              cursor={false}
              isAnimationActive={false}
              content={(props: TooltipContentProps) => <ForestTooltip {...props} format={format} />}
            />
            {truthData.length > 0 && (
              <Scatter
                name="True value"
                data={truthData}
                isAnimationActive={false}
                shape={(props: { cx?: number; cy?: number }) => {
                  const cx = props.cx ?? 0
                  const cy = props.cy ?? 0
                  return (
                    <path
                      d={`M ${cx} ${cy - 8} L ${cx + 8} ${cy} L ${cx} ${cy + 8} L ${cx - 8} ${cy} Z`}
                      fill="none"
                      stroke="var(--ink)"
                      strokeWidth={1.5}
                    />
                  )
                }}
              />
            )}
            <Scatter
              name="Estimates"
              data={data}
              isAnimationActive={false}
              shape={(props: { cx?: number; cy?: number; payload?: Datum }) => (
                <circle
                  cx={props.cx}
                  cy={props.cy}
                  r={4.5}
                  fill={props.payload?.color}
                  stroke="var(--surface)"
                  strokeWidth={2}
                />
              )}
            />
          </ScatterChart>
        </ResponsiveContainer>
      </div>
      {labelSeries && (
        <div className="relative shrink-0" style={{ width: VALUE_COLUMN_WIDTH, height }}>
          <span className="absolute right-0 text-[11px] text-muted-ink" style={{ top: MARGIN.top - 18 }}>
            {labelSeries}, 95% interval
          </span>
          {rows.map((row, i) => (
            <span
              key={row.key}
              className="tabular absolute right-0 flex -translate-y-1/2 items-center gap-1.5 text-[12px] whitespace-nowrap text-ink"
              style={{ top: MARGIN.top + ((i + 0.5) / rows.length) * plotHeight }}
            >
              {labelColor && valueByRow.has(row.key) && (
                <span className="size-1.5 rounded-full" style={{ background: labelColor }} aria-hidden />
              )}
              {valueByRow.get(row.key) ?? ''}
            </span>
          ))}
        </div>
      )}
    </div>
  )
}

function ForestTooltip({ active, payload, format }: TooltipContentProps & { format: ValueFormatter }) {
  if (!active || !payload?.length) return null
  const datum = payload[0]?.payload as Datum | TruthDatum | undefined
  if (!datum) return null
  if ('truth' in datum) {
    return <TooltipCard title={datum.rowLabel} rows={[{ label: 'true value', value: format(datum.x), color: 'var(--ink)' }]} />
  }
  const { point } = datum
  return (
    <TooltipCard
      title={datum.rowLabel}
      rows={[{ label: datum.seriesLabel, value: formatInterval(point.estimate, point.lo, point.hi, format), color: datum.color }]}
      footer="Whisker: 95% interval"
    />
  )
}
