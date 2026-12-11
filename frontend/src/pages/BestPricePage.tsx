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
import { TriangleAlert } from 'lucide-react'
import { useState, type ReactNode } from 'react'

import { isApiError } from '@/api/client'
import { useBestPrice, useBestPriceTable, useProducts } from '@/api/queries'
import type { BestPriceResult, BestPriceRow } from '@/api/schema.gen'
import { EstimateText } from '@/components/common/EstimateText'
import { ExplainButton } from '@/components/common/ExplainSheet'
import { IntervalGlyph } from '@/components/common/IntervalGlyph'
import { niceDomain } from '@/lib/domain'
import { NeedsDrivers } from '@/components/common/NeedsDrivers'
import { NoticeList } from '@/components/common/Notices'
import { PageHeader, PageSheet, Section } from '@/components/common/Page'
import { ProductPicker } from '@/components/common/ProductPicker'
import { useProductParam } from '@/hooks/useProductParam'
import { StatRow, StatTile } from '@/components/common/StatTile'
import { BlockSkeleton, ErrorState } from '@/components/common/States'
import { DataTable, Figure, type Column } from '@/components/charts/Figure'
import { Legend } from '@/components/charts/Legend'
import { profitCurveLegend } from '@/components/charts/legends'
import { ProfitCurveChart } from '@/components/charts/ProfitCurveChart'
import { Badge } from '@/components/ui/badge'
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from '@/components/ui/select'
import { Slider } from '@/components/ui/slider'
import { useDebouncedValue } from '@/hooks/useDebouncedValue'
import { useCurrentDataset } from '@/lib/dataset-context'
import {
  fmt,
  formatDate,
  formatGel,
  formatInterval,
  formatNumber,
  formatSignedPct,
  formatSignedPctValue,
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
  const [guardrails, setGuardrails] = useState<Guardrails>(DEFAULT_GUARDRAILS)
  const applied = useDebouncedValue(guardrails, 350)
  const guardrailBody = { max_change_pct: applied.maxChange, min_margin_pct: applied.minMargin }

  const best = useBestPrice(
    dataset.id,
    productId ? { product_id: productId, days: applied.days, guardrails: guardrailBody } : null,
  )
  const result = best.data
  const notReady = isApiError(best.error, 'analysis_not_ready')

  return (
    <PageSheet>
      <PageHeader
        question="Which price earns the most?"
        simulated={dataset.capabilities.has_truth}
        finding={result ? <BestPriceFinding result={result} /> : 'The profit-maximising price for a product, within your guardrails.'}
        meta={
          result
            ? `Model ${result.model_id}: ${MODEL_SHORT_NAMES[result.model_id]}. ${result.days} days from ${formatDate(result.start_date)}, unit cost ${formatGel(result.unit_cost, 2)}.`
            : undefined
        }
        actions={result ? <ExplainButton datasetId={dataset.id} page="best_price" /> : undefined}
      >
        <div className="flex flex-wrap items-end gap-x-8 gap-y-4">
          {products.data && <ProductPicker products={products.data} value={productId} onChange={setProductId} />}
          <GuardrailControls value={guardrails} onChange={setGuardrails} />
        </div>
      </PageHeader>

      {notReady && <NeedsDrivers dataset={dataset} what="Best price" />}
      {best.error && !notReady && (
        <div className="border-t border-rule px-8 py-6">
          <ErrorState error={best.error} onRetry={() => void best.refetch()} />
        </div>
      )}
      {!best.error && !result && (
        <div className="border-t border-rule px-8 py-7">
          <BlockSkeleton height={360} />
        </div>
      )}
      {result && <Recommendation result={result} stale={best.isFetching || guardrails !== applied} />}
      {!notReady && (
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
      )}
    </PageSheet>
  )
}

function BestPriceFinding({ result }: { result: BestPriceResult }) {
  const change = result.recommended_price / result.current_price - 1
  const pct = fmt.signedPct1
  return (
    <>
      Price {result.product.name} at {formatGel(result.recommended_price)} (range{' '}
      {formatGel(result.recommended_range.lo)} to {formatGel(result.recommended_range.hi)}), {formatSignedPct(change)} from{' '}
      {formatGel(result.current_price)}. Expected profit changes by{' '}
      {formatInterval(result.profit_change_pct.mean, result.profit_change_pct.lo, result.profit_change_pct.hi, pct)}.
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

function Recommendation({ result, stale }: { result: BestPriceResult; stale: boolean }) {
  const gel = fmt.gel
  const pct = fmt.signedPct1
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
            detail={`range ${formatGel(result.recommended_range.lo)} to ${formatGel(result.recommended_range.hi)}`}
          />
          <StatTile label="Current price" value={formatGel(result.current_price)} detail={`unit cost ${formatGel(result.unit_cost)}`} />
          <StatTile
            label="Expected profit at best price"
            value={formatGel(result.expected_profit.mean)}
            detail={
              <span className="flex items-center gap-2">
                <IntervalGlyph value={result.expected_profit.mean} lo={result.expected_profit.lo} hi={result.expected_profit.hi} domain={profitDomain} width={90} height={12} color="var(--series-1)" />
                {formatGel(result.expected_profit.lo)} to {formatGel(result.expected_profit.hi)}
              </span>
            }
          />
          <StatTile
            label="Expected profit now"
            value={formatGel(result.current_profit.mean)}
            detail={
              <span className="flex items-center gap-2">
                <IntervalGlyph value={result.current_profit.mean} lo={result.current_profit.lo} hi={result.current_profit.hi} domain={profitDomain} width={90} height={12} />
                {formatGel(result.current_profit.lo)} to {formatGel(result.current_profit.hi)}
              </span>
            }
          />
          <StatTile
            label="Profit change"
            value={pct(result.profit_change_pct.mean)}
            detail={`${pct(result.profit_change_pct.lo)} to ${pct(result.profit_change_pct.hi)}`}
          />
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
            </dl>
            <NoticeList notices={result.notices} />
          </aside>
        </div>
      </Section>
    </div>
  )
}

const WARNING_LABELS: Record<string, string> = {
  extrapolation: 'Extrapolates',
  at_bound: 'At guardrail',
  no_cost: 'No unit cost',
  inelastic: 'Inelastic',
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
          <EstimateText value={r.recommended_price} lo={r.range_lo} hi={r.range_hi} format={(v) => formatGel(v)} />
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
        r.warning_codes.length === 0 ? (
          <span className="text-faint-ink">{MISSING}</span>
        ) : (
          <span className="flex flex-wrap gap-1">
            {r.warning_codes.map((code) => (
              <Badge key={code} variant="warning">
                <TriangleAlert aria-hidden />
                {WARNING_LABELS[code] ?? code.replaceAll('_', ' ')}
              </Badge>
            ))}
          </span>
        ),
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
