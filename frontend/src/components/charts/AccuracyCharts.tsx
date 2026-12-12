/**
 * Accuracy charts.
 *
 * Predicted vs. actual: daily total units over the test window, the actual series in ink and each
 * model in its own colour. Coverage: for each model and nominal level, the share of actual
 * outcomes that fell inside the prediction interval; a calibrated 95% interval covers about 95%.
 * Feature importance: LightGBM's share of total split gain per feature (what it uses, not by how
 * much a change moves sales).
 */
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  LabelList,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts'
import type { TooltipContentProps, YAxisTickContentProps } from 'recharts'

import type { FeatureImportance, ForecastMetrics, PredVsActualPoint } from '@/api/schema.gen'
import { dateToMs, formatCompact, formatDate, formatDayMonth, formatNumber, formatPct } from '@/lib/format'
import { DEEMPHASIS_INK, FORECAST_MODEL_COLORS, FORECAST_MODEL_SHORT, REFERENCE_INK } from '@/lib/vocabulary'

import { AXIS_LINE, AXIS_TICK, CHART_MARGIN, GRID_STROKE, niceScale } from './axis'
import { TooltipCard } from './ChartTooltip'
import { FORECAST_MODEL_KEYS as MODEL_KEYS } from './legends'
import { importanceRows, type ImportanceRow } from './rows'


export function PredVsActualChart({ points, labels }: { points: readonly PredVsActualPoint[]; labels: Map<string, string> }) {
  const data = points.map((p) => ({ ...p, t: dateToMs(p.date) }))
  const values = points.flatMap((p) => [p.actual, p.seasonal_naive, p.glm, p.lightgbm])
  const ticks = niceScale(Math.min(...values), Math.max(...values), 5)
  const start = data[0]?.t ?? 0
  const end = data.at(-1)?.t ?? 1
  const weekTicks = data.filter((_, i) => i % 7 === 0).map((d) => d.t)

  return (
    <div className="h-[300px] w-full">
      <ResponsiveContainer width="100%" height="100%">
        <LineChart data={data} margin={CHART_MARGIN}>
          <CartesianGrid vertical={false} stroke={GRID_STROKE} />
          <XAxis
            dataKey="t"
            type="number"
            scale="time"
            domain={[start, end]}
            ticks={weekTicks}
            tickFormatter={(t: number) => formatDayMonth(t)}
            tick={AXIS_TICK}
            axisLine={AXIS_LINE}
            tickLine={false}
          />
          <YAxis
            width={56}
            domain={[ticks[0] ?? 'auto', ticks.at(-1) ?? 'auto']}
            ticks={ticks}
            tickFormatter={(v: number) => formatCompact(v)}
            tick={AXIS_TICK}
            axisLine={false}
            tickLine={false}
          />
          <Tooltip
            isAnimationActive={false}
            cursor={{ stroke: 'var(--muted-ink)', strokeWidth: 1 }}
            content={(props: TooltipContentProps) => <PredTooltip {...props} labels={labels} />}
          />
          {MODEL_KEYS.map((key) => (
            <Line
              key={key}
              dataKey={key}
              name={labels.get(key) ?? key}
              stroke={FORECAST_MODEL_COLORS[key]}
              strokeWidth={1.75}
              dot={false}
              activeDot={{ r: 4, strokeWidth: 2, stroke: 'var(--surface)' }}
              isAnimationActive={false}
            />
          ))}
          <Line
            dataKey="actual"
            name="Actual"
            stroke={REFERENCE_INK}
            strokeWidth={2.25}
            dot={false}
            activeDot={{ r: 4.5, strokeWidth: 2, stroke: 'var(--surface)' }}
            isAnimationActive={false}
          />
        </LineChart>
      </ResponsiveContainer>
    </div>
  )
}

function PredTooltip({ active, payload, labels }: TooltipContentProps & { labels: Map<string, string> }) {
  const p = payload?.[0]?.payload as (PredVsActualPoint & { t: number }) | undefined
  if (!active || !p) return null
  return (
    <TooltipCard
      title={formatDate(p.date)}
      rows={[
        { label: 'actual', value: formatNumber(p.actual, 0), color: REFERENCE_INK },
        ...MODEL_KEYS.map((k) => ({
          label: `${labels.get(k) ?? k} (${p[k] >= p.actual ? '+' : ''}${formatNumber(p[k] - p.actual, 0)})`,
          value: formatNumber(p[k], 0),
          color: FORECAST_MODEL_COLORS[k],
        })),
      ]}
    />
  )
}

/**
 * Coverage against nominal: one row per model and level on a 50%..100% scale, the dashed tick
 * at the nominal level, the dot at the observed coverage, a line between them showing the gap.
 */
export function CoverageChart({ metrics }: { metrics: readonly ForecastMetrics[] }) {
  const rows = metrics.flatMap((m) =>
    (
      [
        [0.8, m.coverage_80],
        [0.95, m.coverage_95],
      ] as const
    )
      .filter(([, observed]) => observed !== null)
      .map(([nominal, observed]) => ({ model: m, nominal, observed: observed ?? 0 })),
  )
  if (rows.length === 0) return <p className="text-[13px] text-muted-ink">No model in this backtest produced prediction intervals.</p>
  const width = 300
  const pad = 8
  const x = (v: number) => pad + ((Math.min(1, Math.max(0.5, v)) - 0.5) / 0.5) * (width - 2 * pad)
  return (
    <div className="flex flex-col gap-1">
      <div className="grid grid-cols-[minmax(8rem,1fr)_auto_4.5rem] items-center gap-x-4 text-xs text-muted-ink">
        <span>Model, nominal level</span>
        <span className="flex justify-between" style={{ width }}>
          <span>50%</span>
          <span>75%</span>
          <span>100%</span>
        </span>
        <span className="text-right">Covered</span>
      </div>
      {rows.map(({ model, nominal, observed }) => (
        <div
          key={`${model.model_id}-${nominal}`}
          className="grid grid-cols-[minmax(8rem,1fr)_auto_4.5rem] items-center gap-x-4 border-t border-rule-soft py-1.5 text-[13px]"
        >
          <span className="text-ink-2" title={model.label}>
            {FORECAST_MODEL_SHORT[model.model_id]}, {formatPct(nominal, 0)}
          </span>
          <svg width={width} height={18} role="img" aria-label={`${model.label}: ${formatPct(nominal, 0)} interval covered ${formatPct(observed, 1)}`}>
            <line x1={pad} x2={width - pad} y1={9} y2={9} stroke="var(--chart-grid)" strokeWidth={4} strokeLinecap="round" />
            <line x1={x(nominal)} x2={x(observed)} y1={9} y2={9} stroke={FORECAST_MODEL_COLORS[model.model_id]} strokeWidth={2} />
            <line x1={x(nominal)} x2={x(nominal)} y1={2} y2={16} stroke="var(--muted-ink)" strokeWidth={1.5} strokeDasharray="3 2" />
            <circle cx={x(observed)} cy={9} r={4.5} fill={FORECAST_MODEL_COLORS[model.model_id]} stroke="var(--surface)" strokeWidth={2} />
          </svg>
          <span className="tabular text-right text-ink">{formatPct(observed, 1)}</span>
        </div>
      ))}
      <p className="mt-1 text-xs text-muted-ink">Dashed tick: the nominal level. Dot: share of actual outcomes inside the interval.</p>
    </div>
  )
}

/** Small shares keep a decimal, so a used-but-minor feature does not read as 0%. */
function formatShare(share: number): string {
  return share > 0 && share < 0.01 ? formatPct(share, 1) : formatPct(share, 0)
}

const FEATURE_LABEL_WIDTH = 200

function FeatureTick({ x, y, payload }: Pick<YAxisTickContentProps, 'x' | 'y' | 'payload'>) {
  const label = String(payload.value)
  const max = Math.floor(FEATURE_LABEL_WIDTH / 6.4)
  return (
    <text x={Number(x)} y={Number(y)} textAnchor="end" dominantBaseline="central" fill="var(--ink-2)" fontSize={12}>
      <title>{label}</title>
      {label.length > max ? `${label.slice(0, max - 1)}…` : label}
    </text>
  )
}

export function FeatureImportanceChart({ features }: { features: readonly FeatureImportance[] }) {
  const data = importanceRows(features)
  const height = data.length * 30 + 24
  return (
    <div className="w-full" style={{ height }}>
      <ResponsiveContainer width="100%" height="100%">
        <BarChart data={data} layout="vertical" margin={{ top: 0, right: 48, bottom: 0, left: 0 }}>
          <XAxis type="number" hide domain={[0, 'dataMax']} />
          <YAxis
            type="category"
            dataKey="feature"
            width={FEATURE_LABEL_WIDTH}
            tick={(props: YAxisTickContentProps) => <FeatureTick x={props.x} y={props.y} payload={props.payload} />}
            tickLine={false}
            axisLine={false}
            interval={0}
          />
          <Tooltip
            cursor={{ fill: 'var(--ink)', fillOpacity: 0.04 }}
            isAnimationActive={false}
            content={(props: TooltipContentProps) => {
              const f = props.payload?.[0]?.payload as ImportanceRow | undefined
              if (!props.active || !f) return null
              return (
                <TooltipCard
                  title={f.others ? 'Together' : undefined}
                  rows={[{ label: f.feature, value: formatPct(f.importance, 1), color: f.others ? DEEMPHASIS_INK : 'var(--series-1)' }]}
                  footer={f.others ? f.others.slice(0, 8).join(', ') + (f.others.length > 8 ? ', ...' : '') : undefined}
                />
              )
            }}
          />
          <Bar dataKey="importance" barSize={14} radius={[0, 4, 4, 0]} isAnimationActive={false}>
            {data.map((row) => (
              <Cell key={row.feature} fill={row.others ? DEEMPHASIS_INK : 'var(--series-1)'} />
            ))}
            <LabelList
              dataKey="importance"
              position="right"
              formatter={(v: unknown) => (typeof v === 'number' ? formatShare(v) : '')}
              style={{ fill: 'var(--ink)', fontSize: 11.5 }}
            />
          </Bar>
        </BarChart>
      </ResponsiveContainer>
    </div>
  )
}
