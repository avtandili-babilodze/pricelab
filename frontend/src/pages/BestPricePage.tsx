/**
 * Best price: the price that maximises expected profit, with its uncertainty.
 *
 * Numerically the server searches p in the guardrail bounds for max (p - c)·E[sales(p)]. For a
 * constant elasticity ε < -1 the optimum has a closed form, from d/dp [(p - c)·A·p^ε] = 0:
 *
 *   A·p^(ε-1)·(p + ε(p - c)) = 0   =>   p* = c·ε / (1 + ε)
 *
 * which the page shows next to the numerical answer as a check. The range of the best price is
 * the spread of p* over bootstrap draws of the demand parameters.
 */
import { Coins, Table2 } from 'lucide-react'
import { useId, useState, type ReactNode } from 'react'

import { isApiError } from '@/api/client'
import { useBestPrice, useBestPriceTable, useProducts } from '@/api/queries'
import type { BestPriceRequestBody } from '@/api/endpoints'
import type { BestPriceResult, BestPriceRow } from '@/api/schema.gen'
import { EstimateText } from '@/components/common/EstimateText'
import { ExplainButton } from '@/components/common/ExplainSheet'
import { IntervalGlyph } from '@/components/common/IntervalGlyph'
import { niceDomain } from '@/lib/domain'
import { NeedsDrivers } from '@/components/common/NeedsDrivers'
import { NoticeChips, NoticeList } from '@/components/common/Notices'
import { PageHeader, PageSheet, Section } from '@/components/common/Page'
import { ProductPicker } from '@/components/common/ProductPicker'
import { useProductParam } from '@/hooks/useProductParam'
import { StatRow, StatTile } from '@/components/common/StatTile'
import { BlockSkeleton, EmptyState, ErrorState } from '@/components/common/States'
import { DataTable, Figure, type Column } from '@/components/charts/Figure'
import { Legend } from '@/components/charts/Legend'
import { profitCurveLegend } from '@/components/charts/legends'
import { ProfitCurveChart } from '@/components/charts/ProfitCurveChart'
import { Badge } from '@/components/ui/badge'
import { Button } from '@/components/ui/button'
import { Input } from '@/components/ui/input'
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from '@/components/ui/select'
import { Slider } from '@/components/ui/slider'
import { useDebouncedValue } from '@/hooks/useDebouncedValue'
import { distinctRange, parseCost } from '@/lib/best-price'
import { useCurrentDataset } from '@/lib/dataset-context'
import {
  fmt,
  formatDate,
  formatGel,
  formatInterval,
  formatNumber,
  formatSignedPct,
  formatSignedPctValue,
  getMoneyUnit,
  MISSING,
} from '@/lib/format'
import { cn } from '@/lib/utils'
import { MODEL_SHORT_NAMES } from '@/lib/vocabulary'

interface Guardrails {
  maxChange: number
  minMargin: number
  days: number
}

const DEFAULT_GUARDRAILS: Guardrails = { maxChange: 20, minMargin: 0, days: 7 }

export default function BestPricePage() {
  const dataset = useCurrentDataset()
  const products = useProducts(dataset.id)
  const [productId, setProductId] = useProductParam(products.data)
  const product = products.data?.find((p) => p.product_id === productId)
  // Profit needs a unit cost: from the data when it has one, otherwise typed by hand.
  const needsCost = !dataset.capabilities.has_cost || (product !== undefined && product.unit_cost === null)

  const [guardrails, setGuardrails] = useState<Guardrails>(DEFAULT_GUARDRAILS)
  const applied = useDebouncedValue(guardrails, 350)
  const guardrailBody = { max_change_pct: applied.maxChange, min_margin_pct: applied.minMargin }

  // Without costs in the data one typed cost serves every product (on list-price data every list
  // price is 1, so a cost share carries over); with costs it overrides one product's cost and is
  // dropped when the product changes.
  const [costEntry, setCostEntry] = useState<{ productId: string | undefined; text: string }>({ productId: undefined, text: '' })
  const costText = !dataset.capabilities.has_cost || costEntry.productId === productId ? costEntry.text : ''
  const typedCost = parseCost(costText)
  const debouncedCost = useDebouncedValue(typedCost, 350)
  // Clearing the field takes effect at once; a new number waits for the typing to stop.
  const cost = typedCost === null ? null : debouncedCost
  const waitingForCost = needsCost && cost === null

  const request: BestPriceRequestBody | null =
    productId && !waitingForCost
      ? { product_id: productId, days: applied.days, guardrails: guardrailBody, unit_cost: cost }
      : null
  const best = useBestPrice(dataset.id, request)
  // A disabled query still holds the previous answer as placeholder: never show it under the prompt.
  const result = request ? best.data : undefined
  const notReady = isApiError(best.error, 'analysis_not_ready')
  const stale = best.isFetching || guardrails !== applied || (typedCost !== null && typedCost !== debouncedCost)
  // The data's cost as the search used it (its latest value; the product list holds a typical one).
  const dataCostUsed = cost === null && result && result.product.product_id === productId ? result.unit_cost : null

  return (
    <PageSheet>
      <PageHeader
        question="Which price earns the most?"
        simulated={dataset.capabilities.has_truth}
        finding={result ? <BestPriceFinding result={result} /> : 'The profit-maximising price for a product, within your guardrails.'}
        meta={
          result
            ? `Model ${result.model_id}: ${MODEL_SHORT_NAMES[result.model_id]}. ${result.days} days from ${formatDate(result.start_date)}, unit cost ${formatGel(result.unit_cost, 2)}${cost !== null ? ' (entered by hand)' : ''}.`
            : undefined
        }
        actions={result ? <ExplainButton datasetId={dataset.id} page="best_price" /> : undefined}
      >
        <div className="flex flex-wrap items-start gap-x-8 gap-y-4">
          {products.data && (
            <div className="pt-[22px]">
              <ProductPicker products={products.data} value={productId} onChange={setProductId} />
            </div>
          )}
          <CostField
            text={costText}
            onChange={(text) => setCostEntry({ productId, text })}
            required={needsCost}
            dataCost={needsCost ? null : dataCostUsed}
          />
          <GuardrailControls value={guardrails} onChange={setGuardrails} />
        </div>
      </PageHeader>

      {waitingForCost && (
        <CostPrompt
          productName={product?.name}
          onExample={getMoneyUnit() === 'list' ? () => setCostEntry({ productId, text: '0.60' }) : undefined}
        />
      )}
      {notReady && <NeedsDrivers dataset={dataset} what="Best price" />}
      {best.error && !notReady && request && (
        <div className="border-t border-rule px-8 py-6">
          <ErrorState error={best.error} onRetry={() => void best.refetch()} />
        </div>
      )}
      {request && !best.error && !result && (
        <div className="border-t border-rule px-8 py-7">
          <BlockSkeleton height={360} />
        </div>
      )}
      {result && <Recommendation result={result} stale={stale} costEntered={cost !== null} />}
      {!notReady &&
        (dataset.capabilities.has_cost ? (
          <CategoryTable
            datasetId={dataset.id}
            categories={dataset.categories}
            guardrails={applied}
            onPick={(id) => {
              setProductId(id)
              window.scrollTo({ top: 0, behavior: 'smooth' })
            }}
            selected={productId}
          />
        ) : (
          <NoCostTable />
        ))}
    </PageSheet>
  )
}

/**
 * The unit cost: required when the data has none (the page waits for it), otherwise an optional
 * override of the data's cost. A draft text, so the field can be cleared and retyped freely.
 */
function CostField({
  text,
  onChange,
  required,
  dataCost,
}: {
  text: string
  onChange: (text: string) => void
  required: boolean
  dataCost: number | null
}) {
  const id = useId()
  const listUnits = getMoneyUnit() === 'list'
  const invalid = text.trim() !== '' && parseCost(text) === null
  const empty = text.trim() === ''
  const hint = invalid
    ? 'Enter a positive number, e.g. 0.60.'
    : listUnits
      ? 'A share of the list price (list price = 1.00): 0.60 means a unit costs 60% of it.'
      : required
        ? 'In lari per unit. The data has no cost for this product.'
        : empty
          ? `In lari per unit. Empty: the cost in the data${dataCost === null ? '' : `, ${formatGel(dataCost, 2)}`}.`
          : 'Replaces the cost in the data for this product.'

  return (
    <div className="flex w-56 flex-col gap-2">
      <div className="flex items-baseline justify-between gap-2 text-[13px]">
        <label htmlFor={id} className="font-medium text-ink-2">
          Unit cost
        </label>
        {required && empty && <Badge variant="signal">needed</Badge>}
        {!required && !empty && !invalid && <span className="text-xs text-muted-ink">entered</span>}
      </div>
      <div className="relative">
        {!listUnits && (
          <span className="pointer-events-none absolute inset-y-0 left-2.5 flex items-center text-[13px] text-muted-ink" aria-hidden>
            ₾
          </span>
        )}
        <Input
          id={id}
          inputMode="decimal"
          autoComplete="off"
          autoFocus={required && empty}
          value={text}
          onChange={(e) => onChange(e.target.value)}
          placeholder={required ? (listUnits ? 'e.g. 0.60' : 'required') : 'from the data'}
          aria-invalid={invalid || undefined}
          aria-describedby={`${id}-hint`}
          className={cn('h-8', !listUnits && 'pl-6', required && empty && 'border-signal ring-[3px] ring-ring/25')}
        />
      </div>
      <p id={`${id}-hint`} className={cn('text-xs leading-snug', invalid ? 'text-critical-ink' : 'text-muted-ink')}>
        {hint}
      </p>
    </div>
  )
}

/** Shown instead of a result while the data has no cost and none has been typed. */
function CostPrompt({ productName, onExample }: { productName: string | undefined; onExample?: () => void }) {
  const listUnits = getMoneyUnit() === 'list'
  return (
    <div className="border-t border-rule px-8">
      <EmptyState
        icon={<Coins />}
        title="Enter a unit cost to find the best price"
        action={
          onExample ? (
            <Button variant="outline" size="sm" onClick={onExample}>
              Try 0.60 (a 40% margin at full price)
            </Button>
          ) : undefined
        }
      >
        Profit is (price - unit cost) x expected sales, and this data has no unit costs. Type what one unit
        {productName ? ` of ${productName}` : ''} costs you in <span className="font-medium text-ink-2">Unit cost</span> above
        {listUnits
          ? ', as a share of its list price: prices here are ratios to a list price of 1.00, so 0.60 means a unit costs 60% of the list price.'
          : ', in lari.'}{' '}
        The demand model is already fitted, so the answer comes back at once.
      </EmptyState>
    </div>
  )
}

function BestPriceFinding({ result }: { result: BestPriceResult }) {
  const change = result.recommended_price / result.current_price - 1
  const pct = fmt.signedPct1
  const [lo, hi] = distinctRange(result.recommended_range.lo, result.recommended_range.hi, fmt.gel)
  return (
    <>
      Price {result.product.name} at {formatGel(result.recommended_price)}
      {lo !== null && (
        <>
          {' '}
          (range {formatGel(lo)} to {formatGel(hi)})
        </>
      )}
      , {formatSignedPct(change)} from {formatGel(result.current_price)}. Expected profit changes by{' '}
      {result.profit_change_pct
        ? formatInterval(result.profit_change_pct.mean, result.profit_change_pct.lo, result.profit_change_pct.hi, pct)
        : formatInterval(result.profit_gain.mean, result.profit_gain.lo, result.profit_gain.hi, formatGel)}
      .
    </>
  )
}

function control(label: string, display: string, slider: ReactNode) {
  return (
    <div className="flex w-48 flex-col gap-2">
      <div className="flex items-baseline justify-between text-[13px]">
        <span className="font-medium text-ink-2">{label}</span>
        <span className="tabular text-ink">{display}</span>
      </div>
      {slider}
    </div>
  )
}

function GuardrailControls({ value, onChange }: { value: Guardrails; onChange: (next: Guardrails) => void }) {
  return (
    <fieldset className="flex flex-wrap items-end gap-x-8 gap-y-4">
      <legend className="sr-only">Guardrails</legend>
      {control(
        'Max price change',
        `±${value.maxChange}%`,
        <Slider
          value={[value.maxChange]}
          min={1}
          max={50}
          step={1}
          onValueChange={([v = 20]) => onChange({ ...value, maxChange: v })}
          aria-label="Maximum price change, percent"
        />,
      )}
      {control(
        'Min margin over cost',
        `${value.minMargin}%`,
        <Slider
          value={[value.minMargin]}
          min={0}
          max={60}
          step={1}
          onValueChange={([v = 0]) => onChange({ ...value, minMargin: v })}
          aria-label="Minimum margin over unit cost, percent"
        />,
      )}
      {control(
        'Horizon',
        `${value.days} days`,
        <Slider value={[value.days]} min={1} max={28} step={1} onValueChange={([v = 7]) => onChange({ ...value, days: v })} aria-label="Horizon in days" />,
      )}
    </fieldset>
  )
}

function Recommendation({ result, stale, costEntered }: { result: BestPriceResult; stale: boolean; costEntered: boolean }) {
  const gel = fmt.gel
  const pct = fmt.signedPct1
  const [rangeLo, rangeHi] = distinctRange(result.recommended_range.lo, result.recommended_range.hi, gel)
  const profitDomain = niceDomain([result.expected_profit.lo, result.expected_profit.hi, result.current_profit.lo, result.current_profit.hi])
  const closedForm = result.closed_form_price
  const eps = result.elasticity_used
  const curveRows = result.curve

  const curveColumns: Column<(typeof curveRows)[number]>[] = [
    { header: 'Price', numeric: true, cell: (p) => formatGel(p.price, 2) },
    { header: 'Expected profit (95% band)', numeric: true, cell: (p) => formatInterval(p.profit_mean, p.profit_lo, p.profit_hi, gel) },
    { header: 'Expected units', numeric: true, cell: (p) => formatNumber(p.units_mean, 1) },
  ]

  return (
    <div className={cn('transition-opacity', stale && 'opacity-55')}>
      <div className="border-t border-rule px-8 py-6">
        <StatRow>
          <StatTile
            label="Recommended price"
            value={<span className="text-signal">{formatGel(result.recommended_price)}</span>}
            detail={rangeLo === null ? 'the same in every bootstrap draw' : `range ${formatGel(rangeLo)} to ${formatGel(rangeHi)}`}
          />
          <StatTile label="Current price" value={formatGel(result.current_price)} detail={`unit cost ${formatGel(result.unit_cost)}`} />
          <StatTile
            label="Expected profit at best price"
            value={formatGel(result.expected_profit.mean)}
            detail={
              <span className="flex flex-wrap items-center gap-x-2 gap-y-1">
                <IntervalGlyph value={result.expected_profit.mean} lo={result.expected_profit.lo} hi={result.expected_profit.hi} domain={profitDomain} width={90} height={12} color="var(--series-1)" />
                <span className="tabular whitespace-nowrap">
                  {formatGel(result.expected_profit.lo)} to {formatGel(result.expected_profit.hi)}
                </span>
              </span>
            }
          />
          <StatTile
            label="Expected profit now"
            value={formatGel(result.current_profit.mean)}
            detail={
              <span className="flex flex-wrap items-center gap-x-2 gap-y-1">
                <IntervalGlyph value={result.current_profit.mean} lo={result.current_profit.lo} hi={result.current_profit.hi} domain={profitDomain} width={90} height={12} />
                <span className="tabular whitespace-nowrap">
                  {formatGel(result.current_profit.lo)} to {formatGel(result.current_profit.hi)}
                </span>
              </span>
            }
          />
          {result.profit_change_pct ? (
            <StatTile
              label="Profit change"
              value={pct(result.profit_change_pct.mean)}
              detail={`${pct(result.profit_change_pct.lo)} to ${pct(result.profit_change_pct.hi)}`}
            />
          ) : (
            <StatTile
              label="Profit gain"
              value={formatGel(result.profit_gain.mean)}
              detail={`${formatGel(result.profit_gain.lo)} to ${formatGel(result.profit_gain.hi)}`}
            />
          )}
        </StatRow>
      </div>

      <Section
        title="Profit at each price"
        description="Expected profit over the horizon with its 95% band. The blue wash is where the best price falls in 95% of bootstrap draws; grey zones are prices the data never showed."
      >
        <div className="grid grid-cols-1 gap-x-12 gap-y-8 xl:grid-cols-[minmax(0,1fr)_20rem]">
          <Figure
            label={`Profit curve for ${result.product.name}`}
            legend={<Legend items={profitCurveLegend} />}
            table={{ columns: curveColumns, rows: curveRows, rowKey: (p) => String(p.price) }}
          >
            <ProfitCurveChart result={result} />
          </Figure>
          <aside className="flex flex-col gap-5 text-[13px]">
            <div className="flex flex-col gap-2">
              <h3 className="font-semibold text-ink">Closed-form check</h3>
              <p className="leading-relaxed text-ink-2">
                With a constant elasticity ε, profit (p - c)·A·p<sup>ε</sup> peaks where its derivative is zero:
              </p>
              <p className="rounded-md bg-paper px-3 py-2 text-center text-[15px] text-ink">
                p* = c·ε / (1 + ε)
              </p>
              <p className="leading-relaxed text-ink-2">
                Here ε = {formatNumber(eps, 2)} and c = {formatGel(result.unit_cost, 2)}, so p* ={' '}
                <span className="font-semibold text-ink">{closedForm === null ? 'undefined (needs ε below -1)' : formatGel(closedForm)}</span>.
                {closedForm !== null && (closedForm < result.price_bounds.min || closedForm > result.price_bounds.max) && (
                  <> It lies outside the guardrails, so the search stops at the bound.</>
                )}{' '}
                The numerical search also accounts for competitors, events and the stock cap.
              </p>
            </div>
            <dl className="grid grid-cols-[1fr_auto] gap-x-4 gap-y-1.5">
              <dt className="text-muted-ink">Search range (guardrails)</dt>
              <dd className="tabular text-right text-ink">
                {formatGel(result.price_bounds.min)} to {formatGel(result.price_bounds.max)}
              </dd>
              <dt className="text-muted-ink">Prices seen in the data</dt>
              <dd className="tabular text-right text-ink">
                {formatGel(result.observed_price_range.min)} to {formatGel(result.observed_price_range.max)}
              </dd>
              <dt className="text-muted-ink">Elasticity used</dt>
              <dd className="tabular text-right text-ink">{formatNumber(eps, 2)}</dd>
              <dt className="text-muted-ink">Unit cost</dt>
              <dd className="tabular text-right text-ink">
                {formatGel(result.unit_cost, 2)}
                <span className="text-muted-ink">{costEntered ? ' (entered)' : ' (data)'}</span>
              </dd>
            </dl>
          </aside>
        </div>
        {result.notices.length > 0 && (
          <div className="mt-6 border-t border-rule-soft pt-5">
            <NoticeList notices={result.notices} className="max-w-[110ch]" />
          </div>
        )}
      </Section>
    </div>
  )
}

function CategoryTable({
  datasetId,
  categories,
  guardrails,
  onPick,
  selected,
}: {
  datasetId: string
  categories: readonly string[]
  guardrails: Guardrails
  onPick: (productId: string) => void
  selected: string | undefined
}) {
  const [category, setCategory] = useState<string>(categories[0] ?? '__all__')
  const table = useBestPriceTable(datasetId, {
    category: category === '__all__' ? null : category,
    days: guardrails.days,
    guardrails: { max_change_pct: guardrails.maxChange, min_margin_pct: guardrails.minMargin },
  })
  const rows = table.data?.rows ?? []
  const domain = niceDomain(rows.flatMap((r) => [r.range_lo, r.range_hi, r.current_price].map((v) => (v === null ? null : v / r.current_price))))

  const columns: Column<BestPriceRow>[] = [
    {
      header: 'Product',
      cell: (r) => (
        <button
          type="button"
          onClick={() => onPick(r.product_id)}
          className={cn('text-left hover:text-signal hover:underline focus-visible:outline-none focus-visible:underline', r.product_id === selected && 'font-semibold')}
        >
          {r.name}
        </button>
      ),
    },
    { header: 'Current', numeric: true, cell: (r) => formatGel(r.current_price) },
    {
      header: 'Recommended (range)',
      numeric: true,
      cell: (r) =>
        r.recommended_price === null ? (
          <span className="text-muted-ink">needs unit cost</span>
        ) : (
          <EstimateText value={r.recommended_price} {...rangeProps(r.range_lo, r.range_hi)} format={fmt.gel} />
        ),
    },
    {
      header: 'Relative to current',
      cell: (r) =>
        r.recommended_price === null ? null : (
          <IntervalGlyph
            value={r.recommended_price / r.current_price}
            lo={r.range_lo === null ? null : r.range_lo / r.current_price}
            hi={r.range_hi === null ? null : r.range_hi / r.current_price}
            domain={domain}
            reference={1}
            width={140}
            color="var(--series-1)"
          />
        ),
    },
    { header: 'Price change', numeric: true, cell: (r) => formatSignedPctValue(r.change_pct, 1) },
    { header: 'Profit change', numeric: true, cell: (r) => formatSignedPctValue(r.profit_change_pct, 1) },
    {
      header: 'Warnings',
      cell: (r) =>
        r.warning_codes.length === 0 ? <span className="text-faint-ink">{MISSING}</span> : <NoticeChips codes={r.warning_codes} />,
    },
  ]

  return (
    <Section
      title="Recommendations by category"
      description="Every product of a category under the same guardrails. The glyph shows the recommended price relative to today's (dashed line = no change). Pick a product to see its curve."
      actions={
        <Select value={category} onValueChange={setCategory}>
          <SelectTrigger size="sm" aria-label="Category">
            <SelectValue />
          </SelectTrigger>
          <SelectContent>
            <SelectItem value="__all__">All categories</SelectItem>
            {categories.map((c) => (
              <SelectItem key={c} value={c}>
                {c}
              </SelectItem>
            ))}
          </SelectContent>
        </Select>
      }
    >
      {table.error && <ErrorState error={table.error} onRetry={() => void table.refetch()} />}
      {table.isPending && <BlockSkeleton height={240} />}
      {table.data && (
        <div className={cn('flex flex-col gap-3 transition-opacity', table.isPlaceholderData && 'opacity-55')}>
          {/* Every number is printed, so the table with glyphs is its own accessible view. */}
          <DataTable columns={columns} rows={rows} rowKey={(r) => r.product_id} maxHeight={520} caption="Best price by product" />
          <NoticeList notices={table.data.notices} />
        </div>
      )}
    </Section>
  )
}

function rangeProps(lo: number | null, hi: number | null): { lo: number | null; hi: number | null } {
  const [l, h] = distinctRange(lo, hi, fmt.gel)
  return { lo: l, hi: h }
}

/** The category table prices from the data's costs; without them it has nothing to show. */
function NoCostTable() {
  return (
    <Section
      title="Recommendations by category"
      description="Every product of a category under the same guardrails, side by side."
    >
      <EmptyState icon={<Table2 />} title="This table needs unit costs in the data" className="py-2">
        It prices every product of a category at once, from the unit costs in the data, and this dataset has none. Pick a
        product above and enter its unit cost to get its best price.
      </EmptyState>
    </Section>
  )
}
