/**
 * Profit curve: expected profit over the next days at each candidate price, with its 95% band
 * (bootstrap draws of the demand parameters), the current and recommended prices marked.
 *
 *   profit(p) = (p - c) · E[sales(p | context)],   E[sales] capped by stock.
 *
 * Grey zones are prices the data never showed: the curve there is an extrapolation. The green
 * wash marks the near-optimal prices (expected profit within 1% of the best): a wide wash means
 * the exact price matters little. The whisker along the bottom is the range of the best price
 * across bootstrap draws.
 */
import {
  Area,
  CartesianGrid,
  ComposedChart,
  Line,
  ReferenceArea,
  ReferenceDot,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts'
import type { TooltipContentProps } from 'recharts'

import type { BestPriceResult, ProfitCurvePoint } from '@/api/schema.gen'
import { profitCurveMarks } from '@/lib/best-price'
import { formatInterval, formatNumber, type Money } from '@/lib/format'
import { useMoney } from '@/lib/money'

import { AXIS_LINE, AXIS_TICK, CHART_MARGIN, GRID_STROKE, niceScale } from './axis'
import { TooltipCard } from './ChartTooltip'
import { NEAR_OPTIMAL_COLOR } from './legends'

interface Datum extends ProfitCurvePoint {
  band: [number, number]
}

export function ProfitCurveChart({ result }: { result: BestPriceResult }) {
  const money = useMoney()
  const data: Datum[] = result.curve.map((p) => ({ ...p, band: [p.profit_lo, p.profit_hi] }))
  const { xMin, xMax, nearOptimal, bestRange } = profitCurveMarks(result, money.fmt)
  const xTicks = niceScale(xMin, xMax, 7).filter((t) => t >= xMin && t <= xMax)
  const yTicks = niceScale(Math.min(0, ...data.map((d) => d.profit_lo)), Math.max(...data.map((d) => d.profit_hi)), 5)
  const yMin = yTicks[0] ?? 0
  const ySpan = (yTicks.at(-1) ?? 1) - yMin || 1
  const observed = result.observed_price_range
  // The best price's range over bootstrap draws, as a whisker just above the x axis.
  const whisker = bestRange && { lo: bestRange[0], hi: bestRange[1], y: yMin + ySpan * 0.05, cap: ySpan * 0.025 }
  const closedForm = result.closed_form_price
  // Next to the best price the closed-form line would only crowd the "best" label (the aside gives its value).
  const closedFormVisible =
    closedForm !== null && closedForm >= xMin && closedForm <= xMax && Math.abs(closedForm - result.recommended_price) > (xMax - xMin) * 0.08
  // Near the right edge (the optimum often sits on a guardrail) the label goes to the left of the dot.
  const bestShare = (result.recommended_price - xMin) / (xMax - xMin || 1)
  const bestLabelPosition = bestShare > 0.85 ? 'left' : bestShare < 0.15 ? 'right' : 'top'

  return (
    <div className="h-[340px] w-full">
      <ResponsiveContainer width="100%" height="100%">
        <ComposedChart data={data} margin={{ ...CHART_MARGIN, top: 28, right: 24 }}>
          <CartesianGrid vertical={false} stroke={GRID_STROKE} />
          {xMin < observed.min && (
            <ReferenceArea x1={xMin} x2={observed.min} fill="var(--chart-band)" fillOpacity={0.1} stroke="none" ifOverflow="hidden" />
          )}
          {xMax > observed.max && (
            <ReferenceArea x1={observed.max} x2={xMax} fill="var(--chart-band)" fillOpacity={0.1} stroke="none" ifOverflow="hidden" />
          )}
          {nearOptimal && (
            <ReferenceArea
              x1={nearOptimal[0]}
              x2={nearOptimal[1]}
              fill={NEAR_OPTIMAL_COLOR}
              fillOpacity={0.13}
              stroke="none"
              ifOverflow="hidden"
            />
          )}
          <XAxis
            dataKey="price"
            type="number"
            domain={[xMin, xMax]}
            ticks={xTicks}
            tickFormatter={money.ticks(xTicks)}
            tick={AXIS_TICK}
            axisLine={AXIS_LINE}
            tickLine={false}
          />
          <YAxis
            width={money.suffix ? 84 : 70}
            domain={[yTicks[0] ?? 0, yTicks.at(-1) ?? 'auto']}
            ticks={yTicks}
            tickFormatter={money.ticks(yTicks)}
            tick={AXIS_TICK}
            axisLine={false}
            tickLine={false}
          />
          <ReferenceLine y={0} stroke="var(--chart-axis)" />
          <ReferenceLine
            x={result.current_price}
            stroke="var(--muted-ink)"
            strokeWidth={1.5}
            strokeDasharray="6 4"
            label={{ value: `current ${money.format(result.current_price)}`, position: 'top', fill: 'var(--muted-ink)', fontSize: 11, offset: 10 }}
          />
          {closedFormVisible && (
            <ReferenceLine
              x={closedForm}
              stroke="var(--muted-ink)"
              strokeWidth={1}
              strokeDasharray="2 3"
              label={{ value: 'closed form', position: 'insideTopRight', fill: 'var(--muted-ink)', fontSize: 11 }}
            />
          )}
          <Tooltip
            isAnimationActive={false}
            cursor={{ stroke: 'var(--muted-ink)', strokeWidth: 1 }}
            content={(props: TooltipContentProps) => <CurveTooltip {...props} money={money} near={result.near_optimal_range} />}
          />
          <Area dataKey="band" stroke="none" fill="var(--series-1)" fillOpacity={0.12} isAnimationActive={false} activeDot={false} />
          <Line
            dataKey="profit_mean"
            stroke="var(--series-1)"
            strokeWidth={2}
            dot={false}
            activeDot={{ r: 4, strokeWidth: 2, stroke: 'var(--surface)' }}
            isAnimationActive={false}
          />
          {whisker && (
            <>
              <ReferenceLine
                segment={[
                  { x: whisker.lo, y: whisker.y },
                  { x: whisker.hi, y: whisker.y },
                ]}
                stroke="var(--series-1)"
                strokeWidth={1.75}
              />
              {[whisker.lo, whisker.hi].map((x) => (
                <ReferenceLine
                  key={x}
                  segment={[
                    { x, y: whisker.y - whisker.cap },
                    { x, y: whisker.y + whisker.cap },
                  ]}
                  stroke="var(--series-1)"
                  strokeWidth={1.75}
                />
              ))}
              <ReferenceDot x={result.recommended_price} y={whisker.y} r={3} fill="var(--series-1)" stroke="none" />
            </>
          )}
          <ReferenceDot
            x={result.current_price}
            y={result.current_profit.mean}
            r={5}
            fill="var(--surface)"
            stroke="var(--ink)"
            strokeWidth={2}
          />
          <ReferenceDot
            x={result.recommended_price}
            y={result.expected_profit.mean}
            r={6}
            fill="var(--series-1)"
            stroke="var(--surface)"
            strokeWidth={2}
            label={{
              value: `best ${money.format(result.recommended_price)}`,
              position: bestLabelPosition,
              fill: 'var(--ink)',
              fontSize: 12,
              fontWeight: 600,
              offset: 10,
              // A halo in the surface colour keeps the label readable over the bands and the current-price line.
              stroke: 'var(--surface)',
              strokeWidth: 4,
              paintOrder: 'stroke',
            }}
          />
        </ComposedChart>
      </ResponsiveContainer>
    </div>
  )
}

function CurveTooltip({
  active,
  payload,
  money,
  near,
}: TooltipContentProps & { money: Money; near: BestPriceResult['near_optimal_range'] }) {
  const datum = payload?.[0]?.payload as Datum | undefined
  if (!active || !datum) return null
  const nearOptimal = datum.price >= near.min - 1e-9 && datum.price <= near.max + 1e-9
  return (
    <TooltipCard
      title={`At ${money.format(datum.price)}`}
      rows={[
        { label: 'expected profit', value: formatInterval(datum.profit_mean, datum.profit_lo, datum.profit_hi, money.fmt), color: 'var(--series-1)' },
        { label: 'expected units', value: formatNumber(datum.units_mean, 1), muted: true },
      ]}
      footer={nearOptimal ? 'Within 1% of the best profit' : undefined}
    />
  )
}
