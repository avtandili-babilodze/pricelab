/**
 * Calibration plot (reliability diagram): forecasts are grouped into bins by predicted
 * probability; each dot is a bin's mean prediction (x) against how often a discount really
 * happened in it (y). A calibrated model sits on the diagonal: of all the times it said 30%,
 * about 30% came true. Above the line it was too cautious, below it too confident.
 */
import { CartesianGrid, ReferenceLine, ResponsiveContainer, Scatter, ScatterChart, Tooltip, XAxis, YAxis } from 'recharts'
import type { TooltipContentProps } from 'recharts'

import type { CalibrationBin, ClassifierMetrics } from '@/api/schema.gen'
import { formatInt, formatPct } from '@/lib/format'
import { CLASSIFIER_COLORS } from '@/lib/vocabulary'

import { AXIS_LINE, AXIS_TICK, GRID_STROKE } from './axis'
import { TooltipCard } from './ChartTooltip'

const TICKS = [0, 0.2, 0.4, 0.6, 0.8, 1]

export function CalibrationChart({ bins, labels }: { bins: readonly CalibrationBin[]; labels: Map<ClassifierMetrics['model_id'], string> }) {
  const models = [...new Set(bins.map((b) => b.model_id))]
  return (
    <div className="aspect-square w-full max-w-[420px]">
      <ResponsiveContainer width="100%" height="100%">
        <ScatterChart margin={{ top: 8, right: 16, bottom: 24, left: 4 }}>
          <CartesianGrid stroke={GRID_STROKE} />
          <XAxis
            type="number"
            dataKey="mean_predicted"
            domain={[0, 1]}
            ticks={TICKS}
            tickFormatter={(v: number) => formatPct(v, 0)}
            tick={AXIS_TICK}
            axisLine={AXIS_LINE}
            tickLine={false}
            label={{ value: 'Predicted probability', position: 'insideBottom', offset: -14, fill: 'var(--muted-ink)', fontSize: 11 }}
          />
          <YAxis
            type="number"
            dataKey="observed_rate"
            domain={[0, 1]}
            ticks={TICKS}
            tickFormatter={(v: number) => formatPct(v, 0)}
            tick={AXIS_TICK}
            axisLine={false}
            tickLine={false}
            width={44}
            label={{ value: 'Observed rate', angle: -90, position: 'insideLeft', offset: 8, fill: 'var(--muted-ink)', fontSize: 11 }}
          />
          <ReferenceLine
            segment={[{ x: 0, y: 0 }, { x: 1, y: 1 }]}
            stroke="var(--muted-ink)"
            strokeWidth={1.5}
            strokeDasharray="6 4"
          />
          <Tooltip
            cursor={false}
            isAnimationActive={false}
            content={(props: TooltipContentProps) => <BinTooltip {...props} labels={labels} />}
          />
          {models.map((model) => (
            <Scatter
              key={model}
              name={labels.get(model) ?? model}
              data={bins.filter((b) => b.model_id === model)}
              fill={CLASSIFIER_COLORS[model]}
              line={{ stroke: CLASSIFIER_COLORS[model], strokeWidth: 2 }}
              isAnimationActive={false}
              shape={(props: { cx?: number; cy?: number }) => (
                <circle cx={props.cx} cy={props.cy} r={4.5} fill={CLASSIFIER_COLORS[model]} stroke="var(--surface)" strokeWidth={2} />
              )}
            />
          ))}
        </ScatterChart>
      </ResponsiveContainer>
    </div>
  )
}

function BinTooltip({ active, payload, labels }: TooltipContentProps & { labels: Map<ClassifierMetrics['model_id'], string> }) {
  const bin = payload?.[0]?.payload as CalibrationBin | undefined
  if (!active || !bin) return null
  return (
    <TooltipCard
      title={`${labels.get(bin.model_id) ?? bin.model_id}, forecasts ${formatPct(bin.bin_lo, 0)} to ${formatPct(bin.bin_hi, 0)}`}
      rows={[
        { label: 'mean forecast', value: formatPct(bin.mean_predicted, 1), color: CLASSIFIER_COLORS[bin.model_id] },
        { label: 'happened', value: formatPct(bin.observed_rate, 1), muted: true },
        { label: 'forecasts in bin', value: formatInt(bin.n), muted: true },
      ]}
    />
  )
}
