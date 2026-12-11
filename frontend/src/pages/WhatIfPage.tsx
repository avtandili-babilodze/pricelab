/**
 * What-if: "if I set this price, in this week, with competitors doing X, what happens?"
 *
 * The first request sends only the product id; the server answers with the no-change baseline
 * and the inputs it assumed, which initialise the controls. Every later change is debounced and
 * sent as a full scenario. Intervals come from a parametric bootstrap: coefficient draws from
 * their estimated covariance, each pushed through the demand model; the change vs. baseline is
 * computed per draw (paired), so its interval is narrower than the two outcome intervals suggest.
 */
import { RotateCcw, TriangleAlert } from 'lucide-react'
import { useMemo, useState, type ReactNode } from 'react'

import { isApiError } from '@/api/client'
import type { WhatIfRequestBody } from '@/api/endpoints'
import { useOverview, useProducts, useWhatIf } from '@/api/queries'
import type { CalendarEvent, Interval, ResolvedScenario, WhatIfResult } from '@/api/schema.gen'
import { EstimateText } from '@/components/common/EstimateText'
import { IntervalGlyph } from '@/components/common/IntervalGlyph'
import { niceDomain } from '@/lib/domain'
import { NeedsDrivers } from '@/components/common/NeedsDrivers'
import { NoticeList } from '@/components/common/Notices'
import { PageHeader, PageSheet, Section } from '@/components/common/Page'
import { ProductPicker } from '@/components/common/ProductPicker'
import { useProductParam } from '@/hooks/useProductParam'
import { BlockSkeleton, ErrorState } from '@/components/common/States'
import { DataTable } from '@/components/charts/Figure'
import { Legend } from '@/components/charts/Legend'
import { Button } from '@/components/ui/button'
import { Input } from '@/components/ui/input'
import { Slider } from '@/components/ui/slider'
import { ToggleGroup, ToggleGroupItem } from '@/components/ui/toggle-group'
import { useDebouncedValue } from '@/hooks/useDebouncedValue'
import { useCurrentDataset } from '@/lib/dataset-context'
import {
  fmt,
  formatDate,
  formatGel,
  formatInterval,
  formatNumber,
  formatPct,
  MISSING,
} from '@/lib/format'
import { clamp, cn } from '@/lib/utils'
import { DEEMPHASIS_INK, MODEL_SHORT_NAMES } from '@/lib/vocabulary'

export default function WhatIfPage() {
  const dataset = useCurrentDataset()
  const products = useProducts(dataset.id)
  const [productId, setProductId] = useProductParam(products.data)
  const overview = useOverview(dataset.id)
  // The first call carries only the product: the answer is the baseline that seeds the controls.
  const baseline = useWhatIf(dataset.id, productId ? { product_id: productId } : null)
  const ready = baseline.data && !baseline.isPlaceholderData

  return (
    <PageSheet>
      <PageHeader
        question="What happens if I change the price?"
        simulated={dataset.capabilities.has_truth}
        finding="Set a price or discount, competitor moves, stock and events; the prediction updates against the no-change baseline."
      >
        <div className="flex flex-wrap items-center gap-3">
          {products.data && <ProductPicker products={products.data} value={productId} onChange={setProductId} />}
          {baseline.data && (
            <span className="text-[13px] text-muted-ink">
              Model {baseline.data.model_id}: {MODEL_SHORT_NAMES[baseline.data.model_id]}. List price{' '}
              {formatGel(baseline.data.baseline_inputs.original_price)}, unit cost {formatGel(baseline.data.baseline_inputs.unit_cost)}
            </span>
          )}
        </div>
      </PageHeader>

      {isApiError(baseline.error, 'analysis_not_ready') && <NeedsDrivers dataset={dataset} what="What-if" />}
      {baseline.error && !isApiError(baseline.error, 'analysis_not_ready') && (
        <div className="border-t border-rule px-8 py-6">
          <ErrorState error={baseline.error} onRetry={() => void baseline.refetch()} />
        </div>
      )}
      {!baseline.error && !ready && (
        <div className="grid grid-cols-[340px_1fr] gap-10 border-t border-rule px-8 py-7">
          <BlockSkeleton height={420} />
          <BlockSkeleton height={420} />
        </div>
      )}
      {ready && productId && (
        <Workbench
          key={productId}
          datasetId={dataset.id}
          productId={productId}
          baseline={baseline.data}
          events={overview.data?.events ?? []}
        />
      )}
    </PageSheet>
  )
}

// --- Controls ----------------------------------------------------------------------------------

interface Controls {
  mode: 'price' | 'discount'
  price: number
  competitorPrice: number | null
  competitorOutShare: number | null
  stock: number | null
  events: string[]
  days: number
}

function controlsFrom(inputs: ResolvedScenario): Controls {
  return {
    mode: 'price',
    price: inputs.price,
    competitorPrice: inputs.competitor_price,
    competitorOutShare: inputs.competitor_out_of_stock_share,
    stock: inputs.stock_on_hand,
    events: [...inputs.events],
    days: inputs.days,
  }
}

function sameControls(a: Controls, b: Controls): boolean {
  return (
    a.price === b.price &&
    a.competitorPrice === b.competitorPrice &&
    a.competitorOutShare === b.competitorOutShare &&
    a.stock === b.stock &&
    a.days === b.days &&
    a.events.length === b.events.length &&
    a.events.every((e) => b.events.includes(e))
  )
}

function priceStep(listPrice: number): number {
  if (listPrice >= 1000) return 5
  if (listPrice >= 100) return 1
  return 0.5
}

function Workbench({
  datasetId,
  productId,
  baseline,
  events,
}: {
  datasetId: string
  productId: string
  baseline: WhatIfResult
  events: readonly CalendarEvent[]
}) {
  const base = baseline.baseline_inputs
  const initial = useMemo(() => controlsFrom(base), [base])
  const [controls, setControls] = useState<Controls>(initial)
  const debounced = useDebouncedValue(controls, 350)
  const changed = !sameControls(debounced, initial)

  const request: WhatIfRequestBody | null = changed
    ? {
        product_id: productId,
        days: debounced.days,
        price: debounced.price,
        original_price: base.original_price,
        competitor_price: debounced.competitorPrice,
        competitor_out_of_stock_share: debounced.competitorOutShare,
        stock_on_hand: debounced.stock,
        events: debounced.events,
      }
    : null
  const scenario = useWhatIf(datasetId, request)
  const result = changed ? scenario.data : baseline
  const pending = !sameControls(controls, debounced) || (changed && scenario.isFetching)

  const set = (patch: Partial<Controls>) => setControls((current) => ({ ...current, ...patch }))

  return (
    <>
      <div className="grid grid-cols-1 gap-x-10 gap-y-8 border-t border-rule px-8 py-7 lg:grid-cols-[340px_minmax(0,1fr)]">
        <ScenarioControls
          controls={controls}
          set={set}
          baseline={baseline}
          events={events}
          onReset={() => setControls(initial)}
          changed={!sameControls(controls, initial)}
        />
        <div className="flex min-w-0 flex-col gap-6">
          {scenario.error && <ErrorState error={scenario.error} onRetry={() => void scenario.refetch()} />}
          {result ? <Outcome result={result} stale={pending} /> : <BlockSkeleton height={360} />}
        </div>
      </div>
      {result && <InputsSection result={result} />}
    </>
  )
}

function Field({ label, hint, children }: { label: string; hint?: ReactNode; children: ReactNode }) {
  return (
    <div className="flex flex-col gap-2.5">
      <div className="flex items-baseline justify-between gap-3">
        <span className="text-[13px] font-medium text-ink-2">{label}</span>
        {hint && <span className="tabular text-[13px] text-ink">{hint}</span>}
      </div>
      {children}
    </div>
  )
}

function ScenarioControls({
  controls,
  set,
  baseline,
  events,
  onReset,
  changed,
}: {
  controls: Controls
  set: (patch: Partial<Controls>) => void
  baseline: WhatIfResult
  events: readonly CalendarEvent[]
  onReset: () => void
  changed: boolean
}) {
  const base = baseline.baseline_inputs
  const list = base.original_price
  const observed = baseline.observed_price_range
  const lo = Math.floor(Math.min(observed.min, list * 0.6))
  const hi = Math.ceil(Math.max(observed.max, list * 1.25))
  const discount = clamp(1 - controls.price / list, 0, 0.9)
  const outside = controls.price < observed.min - 1e-9 || controls.price > observed.max + 1e-9

  // Event keys with their labels: the calendar's events plus any the baseline assumed.
  const eventOptions = useMemo(() => {
    const labels = new Map<string, string>()
    for (const e of events) if (!labels.has(e.event)) labels.set(e.event, e.label)
    for (const key of base.events) if (!labels.has(key)) labels.set(key, key.replaceAll('_', ' '))
    // Events the baseline assumed come first, then the rest of the calendar.
    return [...labels].sort(([a], [b]) => Number(base.events.includes(b)) - Number(base.events.includes(a)))
  }, [events, base.events])
  const [allEvents, setAllEvents] = useState(false)
  const shownEvents = allEvents
    ? eventOptions
    : eventOptions.filter(([key], i) => i < 6 || controls.events.includes(key))

  return (
    <aside className="flex flex-col gap-7" aria-label="Scenario">
      <div className="flex items-center justify-between">
        <h2 className="text-[15px] font-semibold text-ink">Scenario</h2>
        <Button variant="ghost" size="sm" onClick={onReset} disabled={!changed}>
          <RotateCcw /> Back to baseline
        </Button>
      </div>

      <Field
        label="Our price"
        hint={
          <>
            {formatGel(controls.price)}
            {discount > 0.004 && <span className="text-muted-ink"> ({formatPct(discount, 0)} off)</span>}
          </>
        }
      >
        <ToggleGroup
          type="single"
          value={controls.mode}
          onValueChange={(v) => v && set({ mode: v as Controls['mode'] })}
          aria-label="Set price by"
        >
          <ToggleGroupItem value="price">Set price</ToggleGroupItem>
          <ToggleGroupItem value="discount">Set discount</ToggleGroupItem>
        </ToggleGroup>
        {controls.mode === 'price' ? (
          <PriceSlider
            value={controls.price}
            min={lo}
            max={hi}
            step={priceStep(list)}
            observed={[observed.min, observed.max]}
            onChange={(price) => set({ price })}
          />
        ) : (
          <Slider
            value={[Math.round(discount * 100)]}
            min={0}
            max={60}
            step={1}
            onValueChange={([d = 0]) => set({ price: Math.round(list * (1 - d / 100) * 100) / 100 })}
            aria-label="Discount off the list price, percent"
          />
        )}
        <div className="flex items-center gap-2">
          <Input
            type="number"
            className="h-8 w-28"
            value={Number(controls.price.toFixed(2))}
            min={0}
            step={priceStep(list)}
            onChange={(e) => {
              const v = Number(e.target.value)
              if (Number.isFinite(v) && v > 0) set({ price: v })
            }}
            aria-label="Our price in lari"
          />
          <span className="text-xs text-muted-ink">
            List price {formatGel(list)}. Seen in the data: {formatGel(observed.min)} to {formatGel(observed.max)}.
          </span>
        </div>
        {outside && (
          <p className="flex gap-1.5 text-[12.5px] text-warning-ink">
            <TriangleAlert className="mt-0.5 size-3.5 shrink-0" aria-hidden />
            Outside the prices seen in the data: the model extrapolates, so treat the answer with care.
          </p>
        )}
      </Field>

      <Field
        label="Cheapest competitor price"
        hint={controls.competitorPrice === null ? 'no data' : formatGel(controls.competitorPrice)}
      >
        {base.competitor_price === null || controls.competitorPrice === null ? (
          <p className="text-xs text-muted-ink">This dataset has no competitor prices; the model has no competitor terms.</p>
        ) : (
          <Slider
            value={[controls.competitorPrice]}
            min={Math.floor(base.competitor_price * 0.65)}
            max={Math.ceil(base.competitor_price * 1.35)}
            step={priceStep(base.competitor_price)}
            onValueChange={([v = 0]) => set({ competitorPrice: v })}
            aria-label="Cheapest in-stock competitor price"
          />
        )}
      </Field>

      <Field
        label="Competitors out of stock"
        hint={controls.competitorOutShare === null ? 'no data' : formatPct(controls.competitorOutShare, 0)}
      >
        {controls.competitorOutShare === null ? (
          <p className="text-xs text-muted-ink">No competitor stock data.</p>
        ) : (
          <Slider
            value={[Math.round(controls.competitorOutShare * 100)]}
            min={0}
            max={100}
            step={5}
            onValueChange={([v = 0]) => set({ competitorOutShare: v / 100 })}
            aria-label="Share of competitors out of stock, percent"
          />
        )}
      </Field>

      <Field label="Our stock at the start" hint={controls.stock === null ? 'not capped' : `${formatNumber(controls.stock, 0)} units`}>
        {controls.stock === null ? (
          <p className="text-xs text-muted-ink">No stock data: sales are not capped by stock.</p>
        ) : (
          <Input
            type="number"
            className="h-8 w-28"
            min={0}
            step={1}
            value={controls.stock}
            onChange={(e) => {
              const v = Math.round(Number(e.target.value))
              if (Number.isFinite(v) && v >= 0) set({ stock: v })
            }}
            aria-label="Our stock in units"
          />
        )}
      </Field>

      <Field label="Scenario length" hint={`${controls.days} ${controls.days === 1 ? 'day' : 'days'}, from ${formatDate(base.start_date)}`}>
        <Slider
          value={[controls.days]}
          min={1}
          max={28}
          step={1}
          onValueChange={([v = 7]) => set({ days: v })}
          aria-label="Scenario length in days"
        />
      </Field>

      <Field label="Events in the scenario">
        <fieldset className="flex flex-wrap gap-1.5">
          <legend className="sr-only">Events</legend>
          {shownEvents.map(([key, label]) => {
            const on = controls.events.includes(key)
            return (
              <button
                key={key}
                type="button"
                aria-pressed={on}
                onClick={() => set({ events: on ? controls.events.filter((e) => e !== key) : [...controls.events, key] })}
                className={cn(
                  'rounded-full border px-2.5 py-1 text-xs transition-colors focus-visible:ring-[3px] focus-visible:ring-ring/40 focus-visible:outline-none',
                  on ? 'border-signal bg-signal-wash font-medium text-signal' : 'border-rule text-ink-2 hover:border-input hover:text-ink',
                )}
              >
                {label}
              </button>
            )
          })}
          {eventOptions.length > shownEvents.length && (
            <Button variant="link" size="xs" onClick={() => setAllEvents(true)}>
              {eventOptions.length - shownEvents.length} more
            </Button>
          )}
        </fieldset>
      </Field>
    </aside>
  )
}

/** A price slider with a rail underneath marking the band of prices seen in the data. */
function PriceSlider({
  value,
  min,
  max,
  step,
  observed,
  onChange,
}: {
  value: number
  min: number
  max: number
  step: number
  observed: [number, number]
  onChange: (value: number) => void
}) {
  const left = ((clamp(observed[0], min, max) - min) / (max - min || 1)) * 100
  const right = ((clamp(observed[1], min, max) - min) / (max - min || 1)) * 100
  return (
    <div className="flex flex-col gap-1.5">
      <Slider value={[value]} min={min} max={max} step={step} onValueChange={([v = value]) => onChange(v)} aria-label="Our price in lari" />
      <div className="relative h-1.5" aria-hidden>
        <div className="absolute inset-y-0 rounded-full bg-ink/25" style={{ left: `${left}%`, width: `${Math.max(0.6, right - left)}%` }} />
      </div>
      <div className="flex justify-between text-[11px] text-muted-ink">
        <span className="tabular">{formatGel(min)}</span>
        <span>dark rail: prices seen in the data</span>
        <span className="tabular">{formatGel(max)}</span>
      </div>
    </div>
  )
}

// --- Outcome -----------------------------------------------------------------------------------

function Outcome({ result, stale }: { result: WhatIfResult; stale: boolean }) {
  const { scenario, baseline, change } = result
  const days = result.inputs.days
  const gel = fmt.gel
  const units = fmt.units1
  const pct = fmt.signedPct1

  const rows: { label: string; sub: string; base: Interval; next: Interval; change: Interval | null; format: (v: number) => string }[] = [
    { label: 'Expected sales', sub: `units over ${days} days, capped by stock`, base: baseline.expected_sales, next: scenario.expected_sales, change: change.sales_pct, format: units },
    { label: 'Revenue', sub: 'price x expected sales', base: baseline.revenue, next: scenario.revenue, change: change.revenue_pct, format: gel },
  ]
  if (scenario.profit && baseline.profit) {
    rows.push({ label: 'Profit', sub: '(price - unit cost) x expected sales', base: baseline.profit, next: scenario.profit, change: change.profit_pct, format: gel })
  }

  const changeDomain = niceDomain(rows.flatMap((r) => (r.change ? [r.change.lo, r.change.hi] : [])), [0])

  return (
    <section aria-label="Predicted outcome" aria-busy={stale} className={cn('flex flex-col gap-5 transition-opacity', stale && 'opacity-55')}>
      <div className="flex flex-col gap-1.5">
        <h2 className="text-[15px] font-semibold text-ink">Predicted outcome</h2>
        <p className="max-w-[72ch] text-[15px] leading-relaxed text-ink-2">
          At {formatGel(result.inputs.price)}
          {result.inputs.discount_depth > 0.004 && <> ({formatPct(result.inputs.discount_depth, 0)} off list)</>}, expected
          sales change by {formatInterval(change.sales_pct.mean, change.sales_pct.lo, change.sales_pct.hi, pct)}
          {change.profit_pct && <> and profit by {formatInterval(change.profit_pct.mean, change.profit_pct.lo, change.profit_pct.hi, pct)}</>}{' '}
          against keeping {formatGel(result.baseline_inputs.price)}.
        </p>
      </div>

      <Legend
        items={[
          { label: 'No change (baseline)', color: DEEMPHASIS_INK, key: 'whisker' },
          { label: 'Scenario', color: 'var(--series-1)', key: 'whisker' },
        ]}
      />

      <div className="grid grid-cols-[minmax(7.5rem,0.7fr)_minmax(0,2fr)_minmax(8.5rem,0.9fr)] items-center gap-x-6 border-t border-rule text-[13px]">
        <span className="py-2 text-xs text-muted-ink">Outcome (95% interval)</span>
        <span className="py-2 text-xs text-muted-ink">Baseline and scenario</span>
        <span className="py-2 text-right text-xs text-muted-ink">Change vs. baseline</span>
        {rows.map((row) => {
          const domain = niceDomain([row.base.lo, row.base.hi, row.next.lo, row.next.hi])
          return (
            <div key={row.label} className="contents">
              <div className="flex flex-col gap-0.5 border-t border-rule-soft py-3.5">
                <span className="font-semibold text-ink">{row.label}</span>
                <span className="text-xs text-muted-ink">{row.sub}</span>
              </div>
              <div className="grid grid-cols-[auto_1fr] items-center gap-x-3 gap-y-1.5 border-t border-rule-soft py-3.5">
                <IntervalGlyph value={row.base.mean} lo={row.base.lo} hi={row.base.hi} domain={domain} width={128} color={DEEMPHASIS_INK} label={`Baseline ${formatInterval(row.base.mean, row.base.lo, row.base.hi, row.format)}`} />
                <EstimateText value={row.base.mean} lo={row.base.lo} hi={row.base.hi} format={row.format} className="whitespace-nowrap [&>span:first-child]:font-normal [&>span:first-child]:text-ink-2" />
                <IntervalGlyph value={row.next.mean} lo={row.next.lo} hi={row.next.hi} domain={domain} width={128} color="var(--series-1)" label={`Scenario ${formatInterval(row.next.mean, row.next.lo, row.next.hi, row.format)}`} />
                <EstimateText value={row.next.mean} lo={row.next.lo} hi={row.next.hi} format={row.format} className="whitespace-nowrap" />
              </div>
              <div className="flex flex-col items-end gap-1 border-t border-rule-soft py-3.5">
                {row.change ? (
                  <>
                    <EstimateText value={row.change.mean} lo={row.change.lo} hi={row.change.hi} format={pct} stacked className="[&>span:first-child]:text-[17px]" />
                    <IntervalGlyph value={row.change.mean} lo={row.change.lo} hi={row.change.hi} domain={changeDomain} reference={0} width={130} height={14} color="var(--ink-2)" />
                  </>
                ) : (
                  <span className="text-muted-ink">{MISSING}</span>
                )}
              </div>
            </div>
          )
        })}
      </div>

      <dl className="grid grid-cols-2 gap-x-8 gap-y-3 text-[13px] sm:grid-cols-3">
        <div className="flex flex-col gap-0.5">
          <dt className="text-xs text-muted-ink">Demand before the stock cap</dt>
          <dd>
            <EstimateText value={scenario.demand.mean} lo={scenario.demand.lo} hi={scenario.demand.hi} format={units} />
          </dd>
        </div>
        <div className="flex flex-col gap-0.5">
          <dt className="text-xs text-muted-ink">Chance of selling out</dt>
          <dd className="tabular text-ink">
            {formatPct(scenario.stockout_probability, 0)}
            <span className="text-muted-ink"> (baseline {formatPct(baseline.stockout_probability, 0)})</span>
          </dd>
        </div>
        <div className="flex flex-col gap-0.5">
          <dt className="text-xs text-muted-ink">Intervals</dt>
          <dd className="text-ink-2">95%, parametric bootstrap</dd>
        </div>
      </dl>

      <NoticeList notices={result.notices} />
    </section>
  )
}

function InputsSection({ result }: { result: WhatIfResult }) {
  const a = result.baseline_inputs
  const b = result.inputs
  const rows: { label: string; base: string; next: string }[] = [
    { label: 'Start date', base: formatDate(a.start_date), next: formatDate(b.start_date) },
    { label: 'Days', base: String(a.days), next: String(b.days) },
    { label: 'Our price', base: formatGel(a.price, 2), next: formatGel(b.price, 2) },
    { label: 'List price', base: formatGel(a.original_price, 2), next: formatGel(b.original_price, 2) },
    { label: 'Discount depth', base: formatPct(a.discount_depth, 1), next: formatPct(b.discount_depth, 1) },
    { label: 'Cheapest competitor price', base: formatGel(a.competitor_price, 2), next: formatGel(b.competitor_price, 2) },
    {
      label: 'Competitors out of stock',
      base: formatPct(a.competitor_out_of_stock_share, 0),
      next: formatPct(b.competitor_out_of_stock_share, 0),
    },
    { label: 'Our stock', base: formatNumber(a.stock_on_hand, 0), next: formatNumber(b.stock_on_hand, 0) },
    { label: 'Events', base: a.events.join(', ') || 'none', next: b.events.join(', ') || 'none' },
    { label: 'Unit cost', base: formatGel(a.unit_cost, 2), next: formatGel(b.unit_cost, 2) },
  ]
  return (
    <Section title="Inputs the model used" description="Everything not set above comes from the product's recent history and the calendar.">
      <DataTable
        className="max-w-3xl"
        columns={[
          { header: 'Input', cell: (r) => r.label },
          { header: 'Baseline', numeric: true, cell: (r) => <span className="text-ink-2">{r.base}</span> },
          { header: 'Scenario', numeric: true, cell: (r) => <span className={r.base !== r.next ? 'font-semibold' : undefined}>{r.next}</span> },
        ]}
        rows={rows}
        rowKey={(r) => r.label}
        caption="Scenario inputs"
      />
    </Section>
  )
}
