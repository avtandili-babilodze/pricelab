/**
 * Best price: the price that maximises expected profit, with its uncertainty.
 *
 * Numerically the server searches p in the guardrail bounds for max (p - c)·E[sales(p)]. For a
 * constant elasticity ε < -1 the optimum has a closed form, from d/dp [(p - c)·A·p^ε] = 0:
 *
 *   A·p^(ε-1)·(p + ε(p - c)) = 0   =>   p* = c·ε / (1 + ε)
 *
 * which the page shows next to the numerical answer as a check. The range of the best price is
 * the spread of p* over bootstrap draws of the demand parameters. The near-optimal range is every
 * price whose expected profit is within 1% of the best: near ε = -1 profit is almost flat and that
 * range gets wide, which says the exact price matters little.
 */
import { Coins, Info } from 'lucide-react'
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
import { NoticeChips, NoticeList, NoticeMarks } from '@/components/common/Notices'
import { PageHeader, PageSheet, Section } from '@/components/common/Page'
import { ProductPicker } from '@/components/common/ProductPicker'
import { useProductParam } from '@/hooks/useProductParam'
import { StatRow, StatTile } from '@/components/common/StatTile'
import { BlockSkeleton, EmptyState, ErrorState } from '@/components/common/States'
import { DataTable, Figure, type Column } from '@/components/charts/Figure'
import { Legend } from '@/components/charts/Legend'
import { NEAR_OPTIMAL_COLOR, profitCurveLegend } from '@/components/charts/legends'
import { ProfitCurveChart } from '@/components/charts/ProfitCurveChart'
import { Badge } from '@/components/ui/badge'
import { Button } from '@/components/ui/button'
import { Input } from '@/components/ui/input'
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from '@/components/ui/select'
import { Slider } from '@/components/ui/slider'
import { Tooltip, TooltipContent, TooltipTrigger } from '@/components/ui/tooltip'
import { useDebouncedValue } from '@/hooks/useDebouncedValue'
import {
  distinctRange,
  keepsPrice,
  nearOptimalSummary,
  parseCost,
  parseCostShare,
  profitCurveMarks,
} from '@/lib/best-price'
import { useCurrentDataset } from '@/lib/dataset-context'
import {
  fmt,
  formatDate,
  formatInterval,
  formatNumber,
  formatPct,
  formatSignedPct,
  formatSignedPctValue,
  MISSING,
  type Money,
} from '@/lib/format'
import { useMoney } from '@/lib/money'
import { bySeverity, commonCodes, noticeInfo } from '@/lib/notices'
import { cn } from '@/lib/utils'
import { MODEL_SHORT_NAMES } from '@/lib/vocabulary'

interface Guardrails {
  maxChange: number
  minMargin: number
  days: number
}

const DEFAULT_GUARDRAILS: Guardrails = { maxChange: 20, minMargin: 0, days: 7 }

/** Result notices the page already puts in its own words. */
const HIDDEN_RESULT_CODES = ['flat_profit']

/** The cost share the category table assumes for products without a cost, in percent. */
const DEFAULT_COST_SHARE_PCT = '60'

/** A cost as the cost field shows it: cents kept below 100 ("0.60", "13.38", "1426.25"). */
function costFieldText(value: number): string {
  const rounded = Math.round(value * 100) / 100
  return Math.abs(rounded) < 100 ? rounded.toFixed(2) : String(rounded)
}

export default function BestPricePage() {
  const dataset = useCurrentDataset()
  const money = useMoney()
  const products = useProducts(dataset.id)
  const [productId, setProductId] = useProductParam(products.data)
  const product = products.data?.find((p) => p.product_id === productId)
  // Profit needs a unit cost: from the data when it has one, otherwise typed by hand.
  const needsCost = !dataset.capabilities.has_cost || (product !== undefined && product.unit_cost === null)
  // The category table assumes a cost share for products without one.
  const missingCosts = !dataset.capabilities.has_cost || (products.data?.some((p) => p.unit_cost === null) ?? false)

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

  const pickRow = (row: BestPriceRow) => {
    setProductId(row.product_id)
    // A cost the table assumed carries over, so the curve above matches the row.
    if (row.cost_assumed && row.unit_cost !== null) setCostEntry({ productId: row.product_id, text: costFieldText(row.unit_cost) })
    window.scrollTo({ top: 0, behavior: 'smooth' })
  }

  return (
    <PageSheet>
      <PageHeader
        question="Which price earns the most?"
        simulated={dataset.capabilities.has_truth}
        finding={result ? <BestPriceFinding result={result} /> : 'The profit-maximising price for a product, within your guardrails.'}
        meta={
          result
            ? `Model ${result.model_id}: ${MODEL_SHORT_NAMES[result.model_id]}. ${result.days} days from ${formatDate(result.start_date)}, unit cost ${money.format(result.unit_cost, 2)}${cost !== null ? ' (entered by hand)' : ''}.`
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
          onExample={money.isShare ? () => setCostEntry({ productId, text: '0.60' }) : undefined}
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
      {!notReady && (
        <CategoryTable
          datasetId={dataset.id}
          categories={dataset.categories}
          guardrails={applied}
          assumeCosts={missingCosts}
          onPick={pickRow}
          selected={productId}
        />
      )}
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
  const money = useMoney()
  const invalid = text.trim() !== '' && parseCost(text) === null
  const empty = text.trim() === ''
  const hint = invalid
    ? 'Enter a positive number, e.g. 0.60.'
    : money.isShare
      ? 'A share of the list price (list price = 1.00): 0.60 means a unit costs 60% of it.'
      : required
        ? `In ${money.name} per unit. The data has no cost for this product.`
        : empty
          ? `In ${money.name} per unit. Empty: the cost in the data${dataCost === null ? '' : `, ${money.format(dataCost, 2)}`}.`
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
        {money.prefix && (
          <span className="pointer-events-none absolute inset-y-0 left-2.5 flex items-center text-[13px] text-muted-ink" aria-hidden>
            {money.prefix}
          </span>
        )}
        <Input
          id={id}
          inputMode="decimal"
          autoComplete="off"
          autoFocus={required && empty}
          value={text}
          onChange={(e) => onChange(e.target.value)}
          placeholder={required ? (money.isShare ? 'e.g. 0.60' : 'required') : 'from the data'}
          aria-invalid={invalid || undefined}
          aria-describedby={`${id}-hint`}
          className={cn('h-8', money.prefix && 'pl-6', money.suffix && 'pr-12', required && empty && 'border-signal ring-[3px] ring-ring/25')}
        />
        {money.suffix && (
          <span className="pointer-events-none absolute inset-y-0 right-2.5 flex items-center text-xs text-muted-ink" aria-hidden>
            {money.suffix}
          </span>
        )}
      </div>
      <p id={`${id}-hint`} className={cn('text-xs leading-snug', invalid ? 'text-critical-ink' : 'text-muted-ink')}>
        {hint}
      </p>
    </div>
  )
}

/** Shown instead of a result while the data has no cost and none has been typed. */
function CostPrompt({ productName, onExample }: { productName: string | undefined; onExample?: () => void }) {
  const money = useMoney()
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
        {money.isShare
          ? ', as a share of its list price: prices here are ratios to a list price of 1.00, so 0.60 means a unit costs 60% of the list price.'
          : `, in ${money.name}.`}{' '}
        The demand model is already fitted, so the answer comes back at once.
      </EmptyState>
    </div>
  )
}

function BestPriceFinding({ result }: { result: BestPriceResult }) {
  const money = useMoney()
  const name = result.product.name
  if (keepsPrice(result, money.fmt)) {
    return (
      <>
        Keep {name} at {money.format(result.current_price)}: no other price within your guardrails is expected to earn more.
      </>
    )
  }
  const change = result.recommended_price / result.current_price - 1
  const [lo, hi] = distinctRange(result.recommended_range.lo, result.recommended_range.hi, money.fmt)
  return (
    <>
      Price {name} at {money.format(result.recommended_price)}
      {lo !== null && (
        <>
          {' '}
          (range {money.format(lo)} to {money.format(hi)})
        </>
      )}
      , {formatSignedPct(change)} from {money.format(result.current_price)}. <ProfitGainSentence result={result} money={money} />
    </>
  )
}

/**
 * The profit gain in words. With a profit today: the percentage change and its interval, then the
 * amount. With none (today's price equals the unit cost) a percentage means nothing, so the
 * amount alone, and why.
 */
function ProfitGainSentence({ result, money }: { result: BestPriceResult; money: Money }) {
  const gain = result.profit_gain
  const pct = result.profit_change_pct
  const days = `${result.days} ${result.days === 1 ? 'day' : 'days'}`
  const digits = money.digitsFor(gain.mean, gain.lo, gain.hi)
  if (pct) {
    return (
      <>
        Expected profit changes by {formatInterval(pct.mean, pct.lo, pct.hi, fmt.signedPct1)}, {money.signed(gain.mean)} over {days}.
      </>
    )
  }
  return (
    <>
      Today&apos;s price only covers the unit cost, so it earns no profit; the best price is expected to earn{' '}
      {formatInterval(gain.mean, gain.lo, gain.hi, (v) => money.format(v, digits))} over {days}.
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
  const money = useMoney()
  const pct = fmt.signedPct1
  const [rangeLo, rangeHi] = distinctRange(result.recommended_range.lo, result.recommended_range.hi, money.fmt)
  const profitDomain = niceDomain([result.expected_profit.lo, result.expected_profit.hi, result.current_profit.lo, result.current_profit.hi])
  const closedForm = result.closed_form_price
  const eps = result.elasticity_used
  const curveRows = result.curve
  const marks = profitCurveMarks(result, money.fmt)
  const nearOptimal = nearOptimalSummary(result, money.fmt)
  const gain = result.profit_gain
  const change = result.profit_change_pct
  // Each estimate prints with its interval in one number of decimals.
  const gainDigits = money.digitsFor(gain.mean, gain.lo, gain.hi)
  const bestDigits = money.digitsFor(result.expected_profit.lo, result.expected_profit.hi)
  const nowDigits = money.digitsFor(result.current_profit.lo, result.current_profit.hi)

  const curveColumns: Column<(typeof curveRows)[number]>[] = [
    { header: 'Price', numeric: true, cell: (p) => money.format(p.price, 2) },
    { header: 'Expected profit (95% band)', numeric: true, cell: (p) => formatInterval(p.profit_mean, p.profit_lo, p.profit_hi, money.fmt) },
    { header: 'Expected units', numeric: true, cell: (p) => formatNumber(p.units_mean, 1) },
  ]

  return (
    <div className={cn('transition-opacity', stale && 'opacity-55')}>
      <div className="flex flex-col gap-5 border-t border-rule px-8 py-6">
        <StatRow>
          <StatTile
            label="Recommended price"
            value={<span className="text-signal">{money.format(result.recommended_price)}</span>}
            detail={rangeLo === null ? 'the same in every bootstrap draw' : `range ${money.format(rangeLo)} to ${money.format(rangeHi)}`}
          />
          <StatTile label="Current price" value={money.format(result.current_price)} detail={`unit cost ${money.format(result.unit_cost)}`} />
          <StatTile
            label="Expected profit at best price"
            value={money.format(result.expected_profit.mean)}
            detail={
              <span className="flex flex-wrap items-center gap-x-2 gap-y-1">
                <IntervalGlyph value={result.expected_profit.mean} lo={result.expected_profit.lo} hi={result.expected_profit.hi} domain={profitDomain} width={90} height={12} color="var(--series-1)" />
                <span className="tabular whitespace-nowrap">
                  {money.format(result.expected_profit.lo, bestDigits)} to {money.format(result.expected_profit.hi, bestDigits)}
                </span>
              </span>
            }
          />
          <StatTile
            label="Expected profit now"
            value={money.format(result.current_profit.mean)}
            detail={
              <span className="flex flex-wrap items-center gap-x-2 gap-y-1">
                <IntervalGlyph value={result.current_profit.mean} lo={result.current_profit.lo} hi={result.current_profit.hi} domain={profitDomain} width={90} height={12} />
                <span className="tabular whitespace-nowrap">
                  {money.format(result.current_profit.lo, nowDigits)} to {money.format(result.current_profit.hi, nowDigits)}
                </span>
              </span>
            }
          />
          <StatTile
            label="Profit gain"
            value={
              <span className="flex flex-wrap items-baseline gap-x-2">
                {money.signed(gain.mean, gainDigits)}
                {change && <span className="text-[15px] font-medium text-muted-ink">{pct(change.mean)}</span>}
              </span>
            }
            detail={
              <>
                <span className="tabular whitespace-nowrap">
                  {money.signed(gain.lo, gainDigits)} to {money.signed(gain.hi, gainDigits)}
                </span>
                {!change && <span className="block">no % change: no profit today</span>}
              </>
            }
          />
        </StatRow>
        <p
          className={cn(
            'flex items-start gap-2.5 border-t border-rule-soft pt-4 text-[13.5px] leading-relaxed',
            nearOptimal.wide ? 'text-ink' : 'text-ink-2',
          )}
        >
          <span
            className="mt-[5px] h-3 w-4 shrink-0 rounded-[3px] border border-black/5"
            style={{ background: `color-mix(in srgb, ${NEAR_OPTIMAL_COLOR} 26%, transparent)` }}
            aria-hidden
          />
          <span className="max-w-[100ch]">{nearOptimal.text}</span>
        </p>
      </div>

      <Section
        title="Profit at each price"
        description="Expected profit over the horizon with its 95% band. The green wash marks prices within 1% of the best profit; the whisker along the bottom is where the best price falls in 95% of bootstrap draws; grey zones are prices the data never showed."
      >
        <div className="grid grid-cols-1 gap-x-12 gap-y-8 xl:grid-cols-[minmax(0,1fr)_20rem]">
          <Figure
            label={`Profit curve for ${result.product.name}`}
            legend={
              <Legend
                items={profitCurveLegend({
                  nearOptimal: marks.nearOptimal !== null,
                  bestRange: marks.bestRange !== null,
                  extrapolation: marks.extrapolation,
                })}
              />
            }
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
                Here ε = {formatNumber(eps, 2)} and c = {money.format(result.unit_cost, 2)}, so p* ={' '}
                <span className="font-semibold text-ink">{closedForm === null ? 'undefined (needs ε below -1)' : money.format(closedForm)}</span>.
                {closedForm !== null && (closedForm < result.price_bounds.min || closedForm > result.price_bounds.max) && (
                  <> It lies outside the guardrails, so the search stops at the bound.</>
                )}{' '}
                The numerical search also accounts for competitors, events and the stock cap.
              </p>
            </div>
            <dl className="grid grid-cols-[1fr_auto] gap-x-4 gap-y-1.5">
              <dt className="text-muted-ink">Search range (guardrails)</dt>
              <dd className="tabular text-right text-ink">
                {money.format(result.price_bounds.min)} to {money.format(result.price_bounds.max)}
              </dd>
              <dt className="text-muted-ink">Prices seen in the data</dt>
              <dd className="tabular text-right text-ink">
                {money.format(result.observed_price_range.min)} to {money.format(result.observed_price_range.max)}
              </dd>
              <dt className="text-muted-ink">Within 1% of the best</dt>
              <dd className="tabular text-right text-ink">
                {money.format(result.near_optimal_range.min)} to {money.format(result.near_optimal_range.max)}
              </dd>
              <dt className="text-muted-ink">Elasticity used</dt>
              <dd className="tabular text-right text-ink">{formatNumber(eps, 2)}</dd>
              <dt className="text-muted-ink">Unit cost</dt>
              <dd className="tabular text-right text-ink">
                {money.format(result.unit_cost, 2)}
                <span className="text-muted-ink">{costEntered ? ' (entered)' : ' (data)'}</span>
              </dd>
            </dl>
          </aside>
        </div>
        {result.notices.length > 0 && (
          <div className="mt-6 border-t border-rule-soft pt-5">
            {/* The near-optimal sentence above already says what `flat_profit` says. */}
            <NoticeList notices={result.notices} hideCodes={HIDDEN_RESULT_CODES} className="max-w-[110ch]" />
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
  assumeCosts,
  onPick,
  selected,
}: {
  datasetId: string
  categories: readonly string[]
  guardrails: Guardrails
  /** Some products have no unit cost: offer a cost share of the list price for them. */
  assumeCosts: boolean
  onPick: (row: BestPriceRow) => void
  selected: string | undefined
}) {
  const money = useMoney()
  const [category, setCategory] = useState<string>(categories[0] ?? '__all__')
  const [shareText, setShareText] = useState(DEFAULT_COST_SHARE_PCT)
  const typedShare = parseCostShare(shareText)
  const share = useDebouncedValue(typedShare, 400)
  const shareInvalid = shareText.trim() !== '' && typedShare === null
  const table = useBestPriceTable(datasetId, {
    category: category === '__all__' ? null : category,
    days: guardrails.days,
    guardrails: { max_change_pct: guardrails.maxChange, min_margin_pct: guardrails.minMargin },
    ...(assumeCosts ? { default_cost_share: share } : {}),
  })
  const rows = table.data?.rows ?? []
  const domain = niceDomain(rows.flatMap((r) => [r.range_lo, r.range_hi, r.current_price].map((v) => (v === null ? null : v / r.current_price))))
  const assumed = rows.filter((r) => r.cost_assumed)
  // When every cost is assumed one note says so; a badge on each row would only repeat it.
  const allAssumed = assumed.length > 0 && assumed.length === rows.length
  // Warnings most rows share are named once above the table and shown as small icons in the rows.
  const common = bySeverity(commonCodes(rows.map((r) => r.warning_codes)).map((c) => ({ ...c, level: noticeInfo(c.code).tone })))
  const isCommon = (code: string) => common.some((c) => c.code === code)
  const assumption = share === null ? 'a share of the list price' : `${formatPct(share, Math.round(share * 1000) % 10 ? 1 : 0)} of the list price`

  const columns: Column<BestPriceRow>[] = [
    {
      header: 'Product',
      cell: (r) => (
        <button
          type="button"
          onClick={() => onPick(r)}
          className={cn('text-left hover:text-signal hover:underline focus-visible:outline-none focus-visible:underline', r.product_id === selected && 'font-semibold')}
        >
          {r.name}
        </button>
      ),
    },
    { header: 'Current', numeric: true, cell: (r) => money.format(r.current_price) },
    {
      header: 'Unit cost',
      numeric: true,
      cell: (r) => <CostCell row={r} money={money} assumption={assumption} badge={!allAssumed} />,
    },
    {
      header: 'Recommended (range)',
      numeric: true,
      cell: (r) =>
        r.recommended_price === null ? (
          <span className="text-muted-ink">needs unit cost</span>
        ) : (
          <EstimateText value={r.recommended_price} {...rangeProps(r.range_lo, r.range_hi, money)} format={money.fmt} />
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
      cell: (r) => {
        if (r.warning_codes.length === 0) return <span className="text-faint-ink">{MISSING}</span>
        const shared = r.warning_codes.filter(isCommon)
        const own = r.warning_codes.filter((code) => !isCommon(code))
        return (
          <span className="flex flex-wrap items-center gap-1">
            {shared.length > 0 && <NoticeMarks codes={shared} />}
            {own.length > 0 && <NoticeChips codes={own} />}
          </span>
        )
      },
    },
  ]

  return (
    <Section
      title="Recommendations by category"
      description="Every product of a category under the same guardrails. The glyph shows the recommended price relative to today's (dashed line = no change). Pick a product to see its curve."
      actions={
        <>
          {assumeCosts && <CostShareField text={shareText} onChange={setShareText} invalid={shareInvalid} />}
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
        </>
      }
    >
      {table.error && <ErrorState error={table.error} onRetry={() => void table.refetch()} />}
      {table.isPending && <BlockSkeleton height={240} />}
      {table.data && (
        <div className={cn('flex flex-col gap-3 transition-opacity', table.isPlaceholderData && 'opacity-55')}>
          {allAssumed && (
            <p className="flex items-start gap-2 text-[13px] leading-relaxed text-ink-2">
              <Info className="mt-[3px] size-4 shrink-0 text-signal" aria-hidden />
              <span>
                The data has no unit costs, so every cost below is assumed: {assumption}. The recommendations move with this
                assumption; for one product, enter its real cost above.
              </span>
            </p>
          )}
          {assumeCosts && share === null && (
            <p className={cn('text-[13px]', shareInvalid ? 'text-critical-ink' : 'text-muted-ink')}>
              {shareInvalid
                ? 'Enter the cost share as a percentage above 0 and below 100, e.g. 60.'
                : 'Enter a cost share to price the products that have no unit cost.'}
            </p>
          )}
          {common.length > 0 && (
            <div className="flex flex-wrap items-center gap-x-4 gap-y-1.5 text-[13px] text-ink-2">
              <span className="text-muted-ink">Most products share these warnings (icons in the rows):</span>
              {common.map((c) => (
                <span key={c.code} className="inline-flex items-center gap-1.5">
                  <NoticeMarks codes={[c.code]} />
                  {noticeInfo(c.code).label}
                  <span className="tabular text-muted-ink">
                    {c.count} of {rows.length}
                  </span>
                </span>
              ))}
            </div>
          )}
          {/* Every number is printed, so the table with glyphs is its own accessible view. */}
          <DataTable columns={columns} rows={rows} rowKey={(r) => r.product_id} maxHeight={520} caption="Best price by product" />
          <NoticeList notices={table.data.notices} hideCodes={allAssumed ? ['cost_assumed'] : []} />
        </div>
      )}
    </Section>
  )
}

/** "Assume unit cost = 60 % of list price": the cost share for products without a cost. */
function CostShareField({ text, onChange, invalid }: { text: string; onChange: (text: string) => void; invalid: boolean }) {
  const id = useId()
  return (
    <div className="flex items-center gap-2 text-[13px] text-ink-2">
      <label htmlFor={id} className="whitespace-nowrap">
        Assume unit cost =
      </label>
      <Input
        id={id}
        inputMode="decimal"
        autoComplete="off"
        value={text}
        onChange={(e) => onChange(e.target.value)}
        aria-invalid={invalid || undefined}
        aria-describedby={`${id}-unit`}
        title={invalid ? 'Enter a percentage above 0 and below 100.' : 'For products with no unit cost in the data.'}
        className="h-8 w-14 px-2 text-right"
      />
      <span id={`${id}-unit`} className="whitespace-nowrap">
        % of list price
      </span>
    </div>
  )
}

/** The unit cost a row used; an assumed one is muted, with a badge and a tooltip that say so. */
function CostCell({ row, money, assumption, badge }: { row: BestPriceRow; money: Money; assumption: string; badge: boolean }) {
  if (row.unit_cost === null) return <span className="text-faint-ink">{MISSING}</span>
  if (!row.cost_assumed) return <>{money.format(row.unit_cost)}</>
  const note = `No unit cost in the data: assumed ${assumption}.`
  return (
    <Tooltip>
      <TooltipTrigger asChild>
        <span className="inline-flex cursor-help items-center justify-end gap-1.5 text-muted-ink" aria-label={`${money.format(row.unit_cost)}, assumed`}>
          {badge && (
            <Badge variant="outline" className="px-1 py-0 text-[10.5px] font-normal text-muted-ink">
              assumed
            </Badge>
          )}
          <span className="tabular underline decoration-faint-ink decoration-dotted underline-offset-[3px]">{money.format(row.unit_cost)}</span>
        </span>
      </TooltipTrigger>
      <TooltipContent>{note}</TooltipContent>
    </Tooltip>
  )
}

function rangeProps(lo: number | null, hi: number | null, money: Money): { lo: number | null; hi: number | null } {
  const [l, h] = distinctRange(lo, hi, money.fmt)
  return { lo: l, hi: h }
}
