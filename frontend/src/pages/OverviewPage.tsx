/**
 * Overview: what is in this dataset. Headline figures, one product's price and sales history
 * against its competitors, statistics per category and the data-quality report.
 */
import { useState } from 'react'

import { useOverview, useProducts, useProductSeries } from '@/api/queries'
import type { CategoryStats, DatasetOverview, Notice, ValidationReport } from '@/api/schema.gen'
import { NoticeList } from '@/components/common/Notices'
import { PageHeader, PageSheet, Section } from '@/components/common/Page'
import { CapabilityList, DegradedList, IssueList } from '@/components/common/Quality'
import { ProductPicker } from '@/components/common/ProductPicker'
import { useProductParam } from '@/hooks/useProductParam'
import { StatRow, StatTile } from '@/components/common/StatTile'
import { BlockSkeleton, ErrorState, PageSkeleton } from '@/components/common/States'
import { DataTable, type Column } from '@/components/charts/Figure'
import { PriceHistoryChart, SalesHistoryChart } from '@/components/charts/HistoryCharts'
import { priceLegend, salesLegend } from '@/components/charts/legends'
import { Legend } from '@/components/charts/Legend'
import { ToggleGroup, ToggleGroupItem } from '@/components/ui/toggle-group'
import { useCurrentDataset } from '@/lib/dataset-context'
import {
  formatCompact,
  formatDateRange,
  formatInt,
  formatNumber,
  formatPct,
  formatSignedPct,
  MISSING,
} from '@/lib/format'
import { useMoney } from '@/lib/money'
import { TABLE_LABELS } from '@/lib/vocabulary'
import { visibleRange, type RangePreset } from '@/lib/series'
import { cn } from '@/lib/utils'

export default function OverviewPage() {
  const dataset = useCurrentDataset()
  const overview = useOverview(dataset.id)

  return (
    <PageSheet>
      {overview.isPending && <PageSkeleton />}
      {overview.isError && (
        <div className="px-8 py-8">
          <ErrorState error={overview.error} onRetry={() => void overview.refetch()} />
        </div>
      )}
      {overview.data && <OverviewContent overview={overview.data} />}
    </PageSheet>
  )
}

function OverviewContent({ overview }: { overview: DatasetOverview }) {
  const { dataset, kpis } = overview
  const period = dataset.frequency === 'weekly' ? 'product-weeks' : 'product-days'
  const notes = dataset.notices.filter((notice) => notice.code === 'dataset_note')
  const money = useMoney()
  return (
    <>
      <PageHeader
        question="What is in this data?"
        simulated={dataset.capabilities.has_truth}
        finding={
          <>
            {formatInt(dataset.n_products)} products in {dataset.categories.length}{' '}
            {dataset.categories.length === 1 ? 'category' : 'categories'}, {dataset.frequency} from{' '}
            {formatDateRange(dataset.start_date, dataset.end_date)}. {formatPct(kpis.discount_frequency, 0)} of {period}{' '}
            were discounted
            {kpis.stockout_rate !== null && <>, and {formatPct(kpis.stockout_rate, 1)} sold out</>}.
          </>
        }
        meta={
          dataset.competitors.length > 0
            ? `Competitors tracked: ${dataset.competitors.join(', ')}.`
            : 'No competitor prices in this dataset.'
        }
      />

      <div className="border-t border-rule px-8 py-6">
        <StatRow>
          <StatTile label="Units sold" value={formatCompact(kpis.total_units)} />
          <StatTile
            label="Revenue"
            value={money.compact(kpis.total_revenue)}
            detail={money.isShare ? 'in list-price units (list price = 1)' : money.unit.currency === null ? 'currency not given at import' : undefined}
          />
          <StatTile
            label="Discounted"
            value={formatPct(kpis.discount_frequency, 0)}
            detail={`of ${period}, ${formatPct(kpis.mean_discount_depth, 1)} off on average`}
          />
          <StatTile label="Our stockout rate" value={formatPct(kpis.stockout_rate, 1)} detail={kpis.stockout_rate === null ? 'no stock data' : `of ${period}`} />
          <StatTile
            label="Competitors out of stock"
            value={formatPct(kpis.competitor_out_of_stock_rate, 1)}
            detail={kpis.competitor_out_of_stock_rate === null ? 'no competitor data' : 'share of competitor listings'}
          />
          <StatTile
            label="Gap to cheapest rival"
            value={kpis.mean_gap_to_cheapest_competitor === null ? MISSING : formatSignedPct(Math.exp(kpis.mean_gap_to_cheapest_competitor) - 1)}
            detail={kpis.mean_gap_to_cheapest_competitor === null ? 'no competitor data' : 'our price vs. cheapest in stock'}
          />
        </StatRow>
      </div>

      <ProductHistorySection datasetId={dataset.id} />
      <CategorySection rows={overview.by_category} frequency={dataset.frequency} />
      <NotesSection notes={notes} />
      <QualitySection report={overview.quality} />
    </>
  )
}

const RANGE_LABELS: Record<RangePreset, string> = { '3m': '3 months', '6m': '6 months', '1y': '1 year', all: 'All' }

function ProductHistorySection({ datasetId }: { datasetId: string }) {
  const money = useMoney()
  const products = useProducts(datasetId)
  const [productId, setProductId] = useProductParam(products.data)
  const series = useProductSeries(datasetId, productId)
  const [preset, setPreset] = useState<RangePreset>('6m')
  const data = series.data
  const range = data ? visibleRange(data, preset) : null

  return (
    <Section
      title="Price and sales history"
      description="Our price against each competitor's, with our discount periods, holidays and sold-out days. Pick any product."
    >
      <div className="mb-5 flex flex-wrap items-center gap-3">
        {products.data && <ProductPicker products={products.data} value={productId} onChange={setProductId} />}
        <ToggleGroup type="single" value={preset} onValueChange={(v) => v && setPreset(v as RangePreset)} aria-label="Time range">
          {(Object.keys(RANGE_LABELS) as RangePreset[]).map((key) => (
            <ToggleGroupItem key={key} value={key}>
              {RANGE_LABELS[key]}
            </ToggleGroupItem>
          ))}
        </ToggleGroup>
        {data && (
          <span className="text-[13px] text-muted-ink">
            {data.product.brand ? `${data.product.brand}, ` : ''}
            {data.product.category}.{' '}
            {data.product.unit_cost === null ? 'No unit cost' : `Unit cost ${money.format(data.product.unit_cost)}`}, typical price{' '}
            {money.format(data.product.mean_price)}
            {money.isShare ? ' (list price = 1)' : ''}.
          </span>
        )}
      </div>
      {series.isError && <ErrorState error={series.error} onRetry={() => void series.refetch()} />}
      {(series.isPending || products.isPending) && !data && (
        <div className="flex flex-col gap-4">
          <BlockSkeleton height={280} />
          <BlockSkeleton height={200} />
        </div>
      )}
      {data && range && (
        <div className={cn('flex flex-col gap-6 transition-opacity', series.isPlaceholderData && 'opacity-55')}>
          <figure className="flex flex-col gap-3" aria-label={`Price history of ${data.product.name}`}>
            <Legend items={priceLegend(data)} />
            <PriceHistoryChart series={data} range={range} />
          </figure>
          <figure className="flex flex-col gap-3" aria-label={`Weekly sales of ${data.product.name}`}>
            <Legend items={salesLegend(data)} />
            <SalesHistoryChart series={data} range={range} />
            {data.points.some((p) => p.true_demand !== null) && (
              <figcaption className="max-w-[80ch] text-xs leading-relaxed text-muted-ink">
                Where the line rises above the bars, the shop was sold out: demand existed but could not become sales.
                Models that read sales as demand miss it; the stockout-corrected model (M2) does not.
              </figcaption>
            )}
          </figure>
        </div>
      )}
    </Section>
  )
}

function CategorySection({ rows, frequency }: { rows: CategoryStats[]; frequency: string }) {
  const money = useMoney()
  const columns: Column<CategoryStats>[] = [
    { header: 'Category', cell: (r) => <span className="font-medium">{r.category}</span> },
    { header: 'Products', numeric: true, cell: (r) => formatInt(r.n_products) },
    { header: 'Mean price', numeric: true, cell: (r) => money.format(r.mean_price) },
    { header: `Units per ${frequency === 'weekly' ? 'week' : 'day'}`, numeric: true, cell: (r) => formatNumber(r.mean_units_per_period, 2) },
    { header: 'Discounted', numeric: true, cell: (r) => formatPct(r.discount_frequency, 1) },
    { header: 'Mean depth', numeric: true, cell: (r) => formatPct(r.mean_discount_depth, 1) },
    { header: 'Sold out', numeric: true, cell: (r) => formatPct(r.stockout_rate, 1) },
  ]
  return (
    <Section title="By category" description="Per product and period. Discount depth is 1 - price / list price, averaged over discounted periods.">
      <DataTable columns={columns} rows={rows} rowKey={(r) => r.category} caption="Statistics by category" className="max-w-5xl" />
    </Section>
  )
}

function NotesSection({ notes }: { notes: readonly Notice[] }) {
  if (notes.length === 0) return null
  return (
    <Section id="notes" title="Notes on this data" description="Where the data comes from and what was changed when it was read in.">
      <NoticeList notices={notes} className="max-w-[100ch] gap-2.5" />
    </Section>
  )
}

function QualitySection({ report }: { report: ValidationReport }) {
  return (
    <Section
      title="Data quality"
      description={`${report.ok ? 'No blocking problems.' : 'Blocking problems found.'} ${report.frequency[0]?.toUpperCase()}${report.frequency.slice(1)} data, ${formatDateRange(report.date_start, report.date_end)}.`}
    >
      <div className="grid grid-cols-1 gap-x-12 gap-y-8 lg:grid-cols-[minmax(0,1fr)_minmax(0,22rem)]">
        <div className="flex flex-col gap-3">
          <h3 className="text-[13px] font-semibold text-ink">Issues</h3>
          {report.issues.length === 0 ? <p className="text-[13px] text-muted-ink">No issues found.</p> : <IssueList issues={report.issues} />}
          <DegradedList sentences={report.degraded} />
        </div>
        <div className="flex flex-col gap-5">
          <div className="flex flex-col gap-2">
            <h3 className="text-[13px] font-semibold text-ink">Inputs available</h3>
            <CapabilityList capabilities={report.capabilities} />
          </div>
          <div className="flex flex-col gap-2">
            <h3 className="text-[13px] font-semibold text-ink">Rows per table</h3>
            <dl className="grid grid-cols-[1fr_auto] gap-x-6 gap-y-1 text-[13px]">
              {Object.entries(report.n_rows).map(([table, n]) => (
                <div key={table} className="contents">
                  <dt className="text-ink-2">{TABLE_LABELS[table] ?? table}</dt>
                  <dd className="tabular text-right text-ink">{formatInt(n)}</dd>
                </div>
              ))}
            </dl>
          </div>
        </div>
      </div>
    </Section>
  )
}
