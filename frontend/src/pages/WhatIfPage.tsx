/**
 * What-if: "if I set this price, in this week, with competitors doing X, what happens?"
 *
 * The first request sends only the product id; the server answers with the no-change baseline
 * and the inputs it assumed, which initialise the controls. Every later change is debounced and
 * sent as a full scenario. Intervals come from a parametric bootstrap: coefficient draws from
 * their estimated covariance, each pushed through the demand model; the change vs. baseline is
 * computed per draw (paired), so its interval is narrower than the two outcome intervals suggest.
 */
import { RotateCcw, TriangleAlert, X } from 'lucide-react'
import { useMemo, useState, type ReactNode } from 'react'

import { isApiError } from '@/api/client'
import type { WhatIfRequestBody } from '@/api/endpoints'
import { useOverview, useProducts, useWhatIf } from '@/api/queries'
import type { CalendarEvent, Interval, Notice, ResolvedScenario, WhatIfResult } from '@/api/schema.gen'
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
import { fmt, formatDate, formatInterval, formatNumber, formatPct, MISSING } from '@/lib/format'
import { useMoney } from '@/lib/money'
import { clamp, cn } from '@/lib/utils'
import { DEEMPHASIS_INK, MODEL_SHORT_NAMES } from '@/lib/vocabulary'
import { parseTypedNumber, priceStep, snapDown, snapUp } from '@/lib/what-if'

export default function WhatIfPage() {
  const dataset = useCurrentDataset()
  const money = useMoney()
  const products = useProducts(dataset.id)
  const [productId, setProductId] = useProductParam(products.data)
  const overview = useOverview(dataset.id)
  // The first call carries only the product: the answer is the baseline that seeds the controls.
  const baseline = useWhatIf(dataset.id, productId ? { product_id: productId } : null)
  const ready = baseline.data && !baseline.isPlaceholderData
  // A unit cost typed in for data without costs; kept when switching products (on such data
  // every product lacks a cost, and the user usually means the same cost share for all).
  const [enteredCost, setEnteredCost] = useState<number | null>(null)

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
              {money.format(baseline.data.baseline_inputs.original_price)},{' '}
              {baseline.data.baseline_inputs.unit_cost === null
                ? 'no unit cost in the data'
                : `unit cost ${money.format(baseline.data.baseline_inputs.unit_cost)}`}
              .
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
          hasStockData={dataset.capabilities.has_stock}
          enteredCost={enteredCost}
          onEnteredCost={setEnteredCost}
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

function Workbench({
  datasetId,
  productId,
  baseline,
  events,
  hasStockData,
  enteredCost,
  onEnteredCost,
}: {
  datasetId: string
  productId: string
  baseline: WhatIfResult
  events: readonly CalendarEvent[]
  hasStockData: boolean
  enteredCost: number | null
  onEnteredCost: (cost: number | null) => void
}) {
  const base = baseline.baseline_inputs
  const initial = useMemo(() => controlsFrom(base), [base])
  const [controls, setControls] = useState<Controls>(initial)
  const debounced = useDebouncedValue(controls, 350)
  // A typed cost only counts where the data has none for this product.
  const needsCost = base.unit_cost === null
  const cost = needsCost ? enteredCost : null
  const debouncedCost = useDebouncedValue(cost, 350)
  const changed = !sameControls(debounced, initial) || debouncedCost !== null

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
        unit_cost: debouncedCost,
      }
    : null
  const scenario = useWhatIf(datasetId, request)
  const result = changed ? scenario.data : baseline
  const pending = !sameControls(controls, debounced) || cost !== debouncedCost || (changed && scenario.isFetching)

  const set = (patch: Partial<Controls>) => setControls((current) => ({ ...current, ...patch }))
  const eventLabels = useMemo(() => eventLabelMap(events), [events])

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
          stockNote={describeStock(baseline.notices, base.stock_on_hand, hasStockData)}
          cost={needsCost ? { value: enteredCost, onChange: onEnteredCost } : null}
        />
        <div className="flex min-w-0 flex-col gap-6">
          {scenario.error && <ErrorState error={scenario.error} onRetry={() => void scenario.refetch()} />}
          {result ? <Outcome result={result} stale={pending} /> : <BlockSkeleton height={360} />}
        </div>
      </div>
      {result && <InputsSection result={result} eventLabels={eventLabels} />}
    </>
  )
}

/** Event key -> display name, from the calendar; unknown keys read as words. */
function eventLabelMap(events: readonly CalendarEvent[]): Map<string, string> {
  const labels = new Map<string, string>()
  for (const e of events) if (!labels.has(e.event)) labels.set(e.event, e.label)
  return labels
}

function eventLabel(key: string, labels: ReadonlyMap<string, string>): string {
  return labels.get(key) ?? key.replaceAll('_', ' ')
}

/** Why the baseline has (or has no) stock cap, in one short sentence under the stock input. */
function describeStock(notices: readonly Notice[], baselineStock: number | null, hasStockData: boolean): string {
  if (baselineStock !== null) {
    return `The data ends with ${formatNumber(baselineStock, 0)} units on hand. Clear the field for no cap.`
  }
  if (hasStockData && notices.some((n) => n.code === 'baseline_stock_zero')) {
    return 'The product had sold out by the end of the data, so the baseline assumes a restock and no cap. Units entered here cap both the baseline and the scenario.'
  }
  return 'The data has no stock levels, so sales are not capped. Units entered here cap both the baseline and the scenario.'
}

/** A committed value as the field shows it: 1450, 13.38, 0.60 (cents kept below 100). */
function fieldText(value: number, digits: number): string {
  const rounded = Number(value.toFixed(digits))
  const decimals = String(rounded).split('.')[1]?.length ?? 0
  return digits >= 2 && Math.abs(rounded) < 100 && decimals < 2 ? rounded.toFixed(2) : String(rounded)
}

/**
 * A number field that keeps what the user types (so it can be cleared and retyped) and commits
 * only valid values. Empty commits null when `allowEmpty`; on blur the committed value shows again.
 */
function NumberField({
  value,
  onCommit,
  digits,
  min = 0,
  allowZero = false,
  allowEmpty = false,
  placeholder,
  ariaLabel,
  className,
}: {
  value: number | null
  onCommit: (value: number | null) => void
  digits: number
  min?: number
  allowZero?: boolean
  allowEmpty?: boolean
  placeholder?: string
  ariaLabel: string
  className?: string
}) {
  const [draft, setDraft] = useState<string | null>(null)
  const shown = draft ?? (value === null ? '' : fieldText(value, digits))
  return (
    <Input
      type="text"
      inputMode="decimal"
      autoComplete="off"
      className={cn('tabular h-8', className)}
      value={shown}
      placeholder={placeholder}
      aria-label={ariaLabel}
      onChange={(e) => {
        const text = e.target.value
        setDraft(text)
        const parsed = parseTypedNumber(text)
        if (parsed === null) {
          if (allowEmpty) onCommit(null)
        } else if (parsed !== undefined && parsed >= min && (allowZero || parsed > 0)) {
          onCommit(parsed)
        }
      }}
      onBlur={() => setDraft(null)}
    />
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
  stockNote,
  cost,
}: {
  controls: Controls
  set: (patch: Partial<Controls>) => void
  baseline: WhatIfResult
  events: readonly CalendarEvent[]
  onReset: () => void
  changed: boolean
  stockNote: string
  /** The unit cost field, shown only when the data has no cost for this product. */
  cost: { value: number | null; onChange: (cost: number | null) => void } | null
}) {
  const base = baseline.baseline_inputs
  const list = base.original_price
  const observed = baseline.observed_price_range
  const step = priceStep(list)
  const lo = snapDown(Math.min(observed.min, list * 0.6), step)
  const hi = snapUp(Math.max(observed.max, list * 1.25), step)
  const money = useMoney()
  const unitName = money.name
  const listUnits = money.isShare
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
            {money.format(controls.price)}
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
            step={step}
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
          <NumberField
            className="w-28 shrink-0"
            value={controls.price}
            digits={2}
            onCommit={(price) => price !== null && set({ price })}
            ariaLabel={`Our price in ${unitName}`}
          />
          <span className="text-xs text-muted-ink">
            List price {money.format(list)}. Seen in the data: {money.format(observed.min)} to {money.format(observed.max)}.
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
        hint={controls.competitorPrice === null ? 'no data' : money.format(controls.competitorPrice)}
      >
        {base.competitor_price === null || controls.competitorPrice === null ? (
          <p className="text-xs text-muted-ink">This dataset has no competitor prices; the model has no competitor terms.</p>
        ) : (
          <Slider
            value={[controls.competitorPrice]}
            min={snapDown(base.competitor_price * 0.65, priceStep(base.competitor_price))}
            max={snapUp(base.competitor_price * 1.35, priceStep(base.competitor_price))}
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
        <div className="flex items-center gap-2">
          <NumberField
            className="w-28"
            value={controls.stock}
            digits={0}
            allowZero
            allowEmpty
            placeholder="no cap"
            onCommit={(stock) => set({ stock: stock === null ? null : Math.round(stock) })}
            ariaLabel="Our stock in units (empty: not capped)"
          />
          <span className="text-xs text-muted-ink">units on hand</span>
          {controls.stock !== null && (
            <Button variant="ghost" size="xs" onClick={() => set({ stock: null })} aria-label="Remove the stock cap">
              <X /> No cap
            </Button>
          )}
        </div>
        <p className="text-xs leading-relaxed text-muted-ink">{stockNote}</p>
      </Field>

      {cost && (
        <Field
          label="Unit cost"
          hint={cost.value === null ? 'not set' : money.format(cost.value)}
        >
          <div className="flex items-center gap-2">
            <NumberField
              className="w-28"
              value={cost.value}
              digits={listUnits ? 3 : 2}
              allowEmpty
              placeholder={listUnits ? 'e.g. 0.60' : 'e.g. 12.50'}
              onCommit={cost.onChange}
              ariaLabel={`Unit cost in ${unitName}`}
            />
            <span className="text-xs text-muted-ink">{listUnits ? 'share of the list price' : `${unitName} per unit`}</span>
          </div>
          <p className="text-xs leading-relaxed text-muted-ink">
            {listUnits
              ? 'The data has no unit costs. Enter what one unit costs you as a share of the list price (list price = 1.00), and profit appears.'
              : 'The data has no unit cost for this product. Enter what one unit costs you, and profit appears.'}
          </p>
        </Field>
      )}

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
  const money = useMoney()
  const left = ((clamp(observed[0], min, max) - min) / (max - min || 1)) * 100
  const right = ((clamp(observed[1], min, max) - min) / (max - min || 1)) * 100
  return (
    <div className="flex flex-col gap-1.5">
      <Slider value={[value]} min={min} max={max} step={step} onValueChange={([v = value]) => onChange(v)} aria-label={`Our price in ${money.name}`} />
      <div className="relative h-1.5" aria-hidden>
        <div className="absolute inset-y-0 rounded-full bg-ink/25" style={{ left: `${left}%`, width: `${Math.max(0.6, right - left)}%` }} />
      </div>
      <div className="flex justify-between text-[11px] text-muted-ink">
        <span className="tabular">{money.format(min)}</span>
        <span>dark rail: prices seen in the data</span>
        <span className="tabular">{money.format(max)}</span>
      </div>
    </div>
  )
}

// --- Outcome -----------------------------------------------------------------------------------

function Outcome({ result, stale }: { result: WhatIfResult; stale: boolean }) {
  const { scenario, baseline, change } = result
  const days = result.inputs.days
  const money = useMoney()
  const gel = money.fmt
  const units = fmt.units1
  const pct = fmt.signedPct1

  const capped = result.inputs.stock_on_hand !== null
  const rows: { label: string; sub: string; base: Interval; next: Interval; change: Interval | null; format: (v: number) => string }[] = [
    {
      label: 'Expected sales',
      sub: `units over ${days} ${days === 1 ? 'day' : 'days'}${capped ? ', capped by stock' : ''}`,
      base: baseline.expected_sales,
      next: scenario.expected_sales,
      change: change.sales_pct,
      format: units,
    },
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
          At {money.format(result.inputs.price)}
          {result.inputs.discount_depth > 0.004 && <> ({formatPct(result.inputs.discount_depth, 0)} off list)</>}, expected
          sales change by {formatInterval(change.sales_pct.mean, change.sales_pct.lo, change.sales_pct.hi, pct)}
          {change.profit_pct && <> and profit by {formatInterval(change.profit_pct.mean, change.profit_pct.lo, change.profit_pct.hi, pct)}</>}{' '}
          against keeping {money.format(result.baseline_inputs.price)}.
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
                    {/* No glyph while nothing changed: a zero-width whisker would be a stray dot. */}
                    {isChange(row.change) && (
                      <IntervalGlyph
                        value={row.change.mean}
                        lo={row.change.lo}
                        hi={row.change.hi}
                        domain={changeDomain}
                        reference={0}
                        width={130}
                        height={14}
                        color="var(--ink-2)"
                        bar
                      />
                    )}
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

/** Any visible change (in percent): at least 0.05 points somewhere in the interval. */
function isChange(change: Interval): boolean {
  return [change.mean, change.lo, change.hi].some((v) => Math.abs(v) >= 0.05)
}

function InputsSection({ result, eventLabels }: { result: WhatIfResult; eventLabels: ReadonlyMap<string, string> }) {
  const money = useMoney()
  const events = (keys: readonly string[]) => keys.map((key) => eventLabel(key, eventLabels)).join(', ') || 'none'
  const a = result.baseline_inputs
  const b = result.inputs
  const rows: { label: string; base: string; next: string }[] = [
    { label: 'Start date', base: formatDate(a.start_date), next: formatDate(b.start_date) },
    { label: 'Days', base: String(a.days), next: String(b.days) },
    { label: 'Our price', base: money.format(a.price, 2), next: money.format(b.price, 2) },
    { label: 'List price', base: money.format(a.original_price, 2), next: money.format(b.original_price, 2) },
    { label: 'Discount depth', base: formatPct(a.discount_depth, 1), next: formatPct(b.discount_depth, 1) },
    { label: 'Cheapest competitor price', base: money.format(a.competitor_price, 2), next: money.format(b.competitor_price, 2) },
    {
      label: 'Competitors out of stock',
      base: formatPct(a.competitor_out_of_stock_share, 0),
      next: formatPct(b.competitor_out_of_stock_share, 0),
    },
    { label: 'Our stock', base: formatNumber(a.stock_on_hand, 0), next: formatNumber(b.stock_on_hand, 0) },
    { label: 'Events', base: events(a.events), next: events(b.events) },
    { label: 'Unit cost', base: money.format(a.unit_cost, 2), next: money.format(b.unit_cost, 2) },
  ]
  return (
    <Section title="Inputs the model used" description="Everything not set above comes from the product's recent history and the calendar.">
      <DataTable
        className="max-w-3xl"
        columns={[
          { header: 'Input', cell: (r) => r.label, className: 'whitespace-nowrap' },
          // Long values (a list of events) wrap inside their column instead of widening the table.
          { header: 'Baseline', numeric: true, className: 'w-[38%] whitespace-normal', cell: (r) => <span className="text-ink-2">{r.base}</span> },
          {
            header: 'Scenario',
            numeric: true,
            className: 'w-[38%] whitespace-normal',
            cell: (r) => <span className={r.base !== r.next ? 'font-semibold' : undefined}>{r.next}</span>,
          },
        ]}
        rows={rows}
        rowKey={(r) => r.label}
        caption="Scenario inputs"
      />
    </Section>
  )
}
