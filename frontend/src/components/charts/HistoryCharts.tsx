/**
 * A product's history on a shared time axis.
 *
 * Price chart: our selling price (slot 1) against each competitor's (slots 2..5), as step lines
 * because prices change in jumps. Shaded blue: days we were discounted. Shaded grey: holidays
 * and retail events. A competitor line breaks where they were out of stock.
 *
 * Sales chart: weekly units sold (bars); for simulated data the true demand before the stock cap
 * (ink line). Days we were sold out are shaded red: there sales stop at the stock level, so
 * demand is censored, and the gap between the line and the bars is the lost sales.
 */
import {
  Bar,
  CartesianGrid,
  ComposedChart,
  Line,
  ReferenceArea,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts'
import type { TooltipContentProps } from 'recharts'

import type { ProductSeries } from '@/api/schema.gen'
import { useElementWidth } from '@/hooks/useElementWidth'
import {
  dateToMs,
  formatCompact,
  formatDate,
  formatInt,
  formatPct,
  formatMonthYear,
  formatDayMonth,
  type Money,
} from '@/lib/format'
import { useMoney } from '@/lib/money'
import { eventsInRange, runsOf, weeklyTotals } from '@/lib/series'
import { REFERENCE_INK, SERIES_COLORS } from '@/lib/vocabulary'

import { AXIS_LINE, AXIS_TICK, CHART_MARGIN, GRID_STROKE, monthTicks, niceScale } from './axis'
import { TooltipCard, type TooltipRow } from './ChartTooltip'
import { competitorColor } from './legends'

const Y_AXIS_WIDTH = 64

/** Both history charts share one y-axis width, so their time axes line up; a code after the number ("1,200 AMD") needs more. */
function yAxisWidth(money: Money): number {
  return Y_AXIS_WIDTH + (money.suffix ? 18 : 0)
}

function timeTickFormatter(start: number, end: number) {
  return (t: number) => (end - start > 200 * 86_400_000 ? formatMonthYear(t) : formatDayMonth(t))
}

// --- Price -------------------------------------------------------------------------------------

const competitorKey = (i: number) => `c${i}`

interface PriceDatum {
  t: number
  us: number
  original: number
  depth: number
  /** Competitor prices by key c0, c1, ...; "c0_out" is 1 when that competitor was out of stock. */
  [competitor: string]: number | null
}

export function PriceHistoryChart({ series, range }: { series: ProductSeries; range: [number, number] }) {
  const money = useMoney()
  const [start, end] = range

  const byDate = new Map<string, PriceDatum>()
  for (const p of series.points) {
    const t = dateToMs(p.date)
    if (t < start || t > end) continue
    byDate.set(p.date, { t, us: p.price, original: p.original_price, depth: p.discount_depth })
  }
  series.competitors.forEach((competitor, i) => {
    for (const p of competitor.points) {
      const datum = byDate.get(p.date)
      if (datum) {
        datum[competitorKey(i)] = p.price
        datum[`${competitorKey(i)}_out`] = p.in_stock ? 0 : 1
      }
    }
  })
  const data = [...byDate.values()]

  const visiblePoints = series.points.filter((p) => {
    const t = dateToMs(p.date)
    return t >= start && t <= end
  })
  const discounts = runsOf(visiblePoints, (p) => p.discount_depth > 0.005)
  const events = eventsInRange(series.events, start, end)

  const values = data.flatMap((d) => [d.us, ...series.competitors.map((_, i) => d[competitorKey(i)])])
  const finite = values.filter((v): v is number => typeof v === 'number' && v > 0)
  const yTicks = niceScale(Math.min(...finite), Math.max(...finite), 5)

  return (
    <div className="h-[280px] w-full">
      <ResponsiveContainer width="100%" height="100%">
        <ComposedChart data={data} margin={CHART_MARGIN}>
          <CartesianGrid vertical={false} stroke={GRID_STROKE} />
          {events.map((e) => (
            <ReferenceArea
              key={`${e.event}-${e.start}`}
              x1={Math.max(e.startMs, start)}
              x2={Math.min(e.endMs, end)}
              fill="var(--chart-band)"
              fillOpacity={0.1}
              stroke="none"
              ifOverflow="hidden"
            />
          ))}
          {discounts.map((span) => (
            <ReferenceArea
              key={`d-${span.start}`}
              x1={span.start}
              x2={Math.min(span.end, end)}
              fill="var(--series-1)"
              fillOpacity={0.1}
              stroke="none"
              ifOverflow="hidden"
            />
          ))}
          <XAxis
            dataKey="t"
            type="number"
            scale="time"
            domain={[start, end]}
            ticks={monthTicks(start, end)}
            tickFormatter={timeTickFormatter(start, end)}
            tick={AXIS_TICK}
            axisLine={AXIS_LINE}
            tickLine={false}
          />
          <YAxis
            width={yAxisWidth(money)}
            domain={[yTicks[0] ?? 'auto', yTicks.at(-1) ?? 'auto']}
            ticks={yTicks}
            tickFormatter={money.ticks(yTicks)}
            tick={AXIS_TICK}
            axisLine={false}
            tickLine={false}
          />
          <Tooltip
            isAnimationActive={false}
            cursor={{ stroke: 'var(--muted-ink)', strokeWidth: 1 }}
            content={(props: TooltipContentProps) => <PriceTooltip {...props} series={series} money={money} />}
          />
          {series.competitors.map((c, i) => (
            <Line
              key={c.competitor}
              dataKey={competitorKey(i)}
              name={c.competitor}
              type="stepAfter"
              stroke={competitorColor(i)}
              strokeWidth={1.5}
              strokeOpacity={0.9}
              dot={false}
              activeDot={{ r: 4, strokeWidth: 2, stroke: 'var(--surface)' }}
              isAnimationActive={false}
            />
          ))}
          <Line
            dataKey="us"
            name="Our price"
            type="stepAfter"
            stroke={SERIES_COLORS[0]}
            strokeWidth={2.25}
            dot={false}
            activeDot={{ r: 4.5, strokeWidth: 2, stroke: 'var(--surface)' }}
            isAnimationActive={false}
          />
        </ComposedChart>
      </ResponsiveContainer>
    </div>
  )
}

function PriceTooltip({ active, payload, series, money }: TooltipContentProps & { series: ProductSeries; money: Money }) {
  const datum = payload?.[0]?.payload as PriceDatum | undefined
  if (!active || !datum) return null
  const rows: TooltipRow[] = [
    {
      label: datum.depth > 0.005 ? `our price, ${formatPct(datum.depth, 0)} off ${money.format(datum.original)}` : 'our price',
      value: money.format(datum.us),
      color: SERIES_COLORS[0],
    },
    ...series.competitors.map((c, i) => {
      const price = datum[`c${i}`]
      const out = datum[`c${i}_out`] === 1
      return {
        label: out ? `${c.competitor}, out of stock` : c.competitor,
        value: money.format(price),
        color: competitorColor(i),
        muted: out,
      }
    }),
  ]
  const events = eventsInRange(series.events, datum.t, datum.t).map((e) => e.label)
  return <TooltipCard title={formatDate(datum.t)} rows={rows} footer={events.length ? events.join(', ') : undefined} />
}

// --- Sales -------------------------------------------------------------------------------------

export function SalesHistoryChart({ series, range }: { series: ProductSeries; range: [number, number] }) {
  const money = useMoney()
  const [start, end] = range
  const [ref, width] = useElementWidth<HTMLDivElement>()
  const weeks = weeklyTotals(series, start, end)
  const visiblePoints = series.points.filter((p) => {
    const t = dateToMs(p.date)
    return t >= start && t <= end
  })
  const stockouts = runsOf(visiblePoints, (p) => p.is_stockout)
  const hasDemand = weeks.some((w) => w.demand !== null)
  const peak = Math.max(1, ...weeks.map((w) => Math.max(w.units, w.demand ?? 0)))
  const yTicks = niceScale(0, peak, 4)
  const plotWidth = Math.max(0, width - yAxisWidth(money) - CHART_MARGIN.left - CHART_MARGIN.right)
  const barSize = Math.max(2, Math.min(24, (plotWidth / Math.max(1, weeks.length)) * 0.62))

  return (
    <div ref={ref} className="h-[200px] w-full">
      <ResponsiveContainer width="100%" height="100%">
        <ComposedChart data={weeks} margin={CHART_MARGIN}>
          <CartesianGrid vertical={false} stroke={GRID_STROKE} />
          {stockouts.map((span) => (
            <ReferenceArea
              key={`s-${span.start}`}
              x1={span.start}
              x2={Math.min(span.end, end)}
              fill="var(--status-critical)"
              fillOpacity={0.14}
              stroke="none"
              ifOverflow="hidden"
            />
          ))}
          <XAxis
            dataKey="t"
            type="number"
            scale="time"
            domain={[start, end]}
            ticks={monthTicks(start, end)}
            tickFormatter={timeTickFormatter(start, end)}
            tick={AXIS_TICK}
            axisLine={AXIS_LINE}
            tickLine={false}
          />
          <YAxis
            width={yAxisWidth(money)}
            domain={[0, yTicks.at(-1) ?? 'auto']}
            ticks={yTicks}
            tickFormatter={(v: number) => formatCompact(v)}
            tick={AXIS_TICK}
            axisLine={false}
            tickLine={false}
          />
          <Tooltip
            isAnimationActive={false}
            cursor={{ fill: 'var(--ink)', fillOpacity: 0.04 }}
            content={(props: TooltipContentProps) => <SalesTooltip {...props} />}
          />
          <Bar dataKey="units" name="Units sold" fill={SERIES_COLORS[0]} barSize={barSize} radius={[3, 3, 0, 0]} isAnimationActive={false} />
          {hasDemand && (
            <Line
              dataKey="demand"
              name="True demand"
              type="monotone"
              stroke={REFERENCE_INK}
              strokeWidth={2}
              dot={false}
              activeDot={{ r: 4, strokeWidth: 2, stroke: 'var(--surface)' }}
              isAnimationActive={false}
            />
          )}
        </ComposedChart>
      </ResponsiveContainer>
    </div>
  )
}

function SalesTooltip({ active, payload }: TooltipContentProps) {
  const week = payload?.[0]?.payload as ReturnType<typeof weeklyTotals>[number] | undefined
  if (!active || !week) return null
  const rows: TooltipRow[] = [{ label: 'units sold', value: formatInt(week.units), color: SERIES_COLORS[0] }]
  if (week.demand !== null) {
    rows.push({ label: 'true demand', value: formatInt(week.demand), color: REFERENCE_INK })
    if (week.demand > week.units) rows.push({ label: 'lost to stockouts', value: formatInt(week.demand - week.units), muted: true })
  }
  return (
    <TooltipCard
      title={`Week of ${formatDate(week.weekStart)}`}
      rows={rows}
      footer={week.stockoutDays > 0 ? `Sold out on ${week.stockoutDays} of ${week.days} days` : undefined}
    />
  )
}

