/**
 * Drivers: how strongly price, competitors, events and stock move sales, per model M0-M4.
 *
 * Elasticities are coefficients on log prices (a 1% price change moves expected sales by about
 * ε%); event, stockout and stock effects are multiplicative lifts, shown as % = 100·(exp(b) - 1)
 * with the interval transformed the same way. The naive/corrected toggle shows how the
 * estimates move when censoring and endogeneity are handled.
 */
import { useMemo, useState } from 'react'

import { useAnalysisRun } from '@/api/jobs'
import { useAnalysis } from '@/api/queries'
import type { DriversResult, Estimate, ModelFit } from '@/api/schema.gen'
import { AnalysisFrame } from '@/components/common/AnalysisFrame'
import { EstimateText } from '@/components/common/EstimateText'
import { NoticeList } from '@/components/common/Notices'
import { Block, Section } from '@/components/common/Page'
import { DataTable, Figure, type Column } from '@/components/charts/Figure'
import { ForestPlot, type ForestPoint, type ForestRow, type ForestSeries } from '@/components/charts/ForestPlot'
import { Legend, type LegendItem } from '@/components/charts/Legend'
import { Badge } from '@/components/ui/badge'
import { Checkbox } from '@/components/ui/checkbox'
import { Label } from '@/components/ui/label'
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from '@/components/ui/select'
import { Switch } from '@/components/ui/switch'
import { ToggleGroup, ToggleGroupItem } from '@/components/ui/toggle-group'
import { useCurrentDataset } from '@/lib/dataset-context'
import {
  formatInt,
  formatInterval,
  formatNumber,
  formatPValue,
  formatSeconds,
  formatSignedPctValue,
  numberTickFormatter,
  MISSING,
} from '@/lib/format'
import { isFiniteNumber } from '@/lib/utils'
import {
  CORRECTED_MODELS,
  MODEL_COLORS,
  MODEL_IDS,
  MODEL_SHORT_NAMES,
  NAIVE_MODELS,
  REFERENCE_INK,
  type ModelId,
} from '@/lib/vocabulary'

type View = 'corrected' | 'naive' | 'all'

const VIEW_MODELS: Record<View, readonly ModelId[]> = {
  corrected: CORRECTED_MODELS,
  naive: NAIVE_MODELS,
  all: MODEL_IDS,
}

export default function DriversPage() {
  const dataset = useCurrentDataset()
  const query = useAnalysis(dataset.id, 'drivers')
  const run = useAnalysisRun(dataset.id, 'drivers', dataset)
  const [models, setModels] = useState<ModelId[]>([...MODEL_IDS])

  return (
    <AnalysisFrame
      kind="drivers"
      dataset={dataset}
      query={query}
      run={run}
      config={{ models }}
      settings={<ModelChoice value={models} onChange={setModels} />}
      question="What moves sales?"
      finding={(result) => <DriversFinding result={result} />}
      emptyText={
        <>
          Fits the model ladder M0 to M4 on this dataset: from a naive regression of sales on price to models that
          correct for stockouts (censoring) and for prices that react to demand (endogeneity). Takes from a few seconds
          to a minute.
        </>
      }
      runLabel="Estimate drivers"
      explainPage="drivers"
      simulated={dataset.capabilities.has_truth}
    >
      {(result) => <DriversContent result={result} />}
    </AnalysisFrame>
  )
}

function ModelChoice({ value, onChange }: { value: ModelId[]; onChange: (models: ModelId[]) => void }) {
  return (
    <fieldset className="flex flex-col gap-2.5">
      <legend className="mb-2 text-[13px] text-muted-ink">Models to fit (models that need missing data are skipped)</legend>
      {MODEL_IDS.map((id) => {
        const checked = value.includes(id)
        return (
          <Label key={id} className="font-normal text-ink">
            <Checkbox
              checked={checked}
              disabled={checked && value.length === 1}
              onCheckedChange={(next) =>
                onChange(next ? MODEL_IDS.filter((m) => m === id || value.includes(m)) : value.filter((m) => m !== id))
              }
            />
            <span className="font-medium">{id}</span> {MODEL_SHORT_NAMES[id]}
          </Label>
        )
      })}
    </fieldset>
  )
}

// --- Data helpers ------------------------------------------------------------------------------

function okModels(result: DriversResult): ModelFit[] {
  return result.models.filter((m) => m.status === 'ok')
}

function primaryModel(result: DriversResult): ModelFit | undefined {
  return result.models.find((m) => m.model_id === result.primary_model_id)
}

/** "Small kitchen" from "elasticity:Small kitchen", "all" for the pooled M0 term. */
function rowKeyOf(estimate: Estimate): string {
  return estimate.category ?? estimate.term.split(':').slice(1).join(':') ?? estimate.term
}

/** A lift in % with its interval, from the API's effect_pct fields (or computed from the log scale). */
/** A log-scale coefficient b as a multiplicative lift in percent: 100·(exp(b) - 1). */
function toPct(b: number): number {
  return 100 * (Math.exp(b) - 1)
}

function liftOf(e: Estimate): { value: number; lo: number | null; hi: number | null } {
  return {
    value: e.effect_pct ?? toPct(e.estimate),
    lo: e.effect_pct_ci_low ?? (isFiniteNumber(e.ci_low) ? toPct(e.ci_low) : null),
    hi: e.effect_pct_ci_high ?? (isFiniteNumber(e.ci_high) ? toPct(e.ci_high) : null),
  }
}

const fmt2 = (v: number) => formatNumber(v, 2)
const fmtPct = (v: number) => formatSignedPctValue(v, 0)

// --- Finding -----------------------------------------------------------------------------------

/**
 * ε is d log(sales) / d log(price): a 1% price cut changes sales by about -ε percent, so the
 * interval of the effect of a cut is the interval of ε with its sign flipped (ends swapped).
 */
function cut(e: Estimate): string {
  return formatInterval(
    -e.estimate,
    isFiniteNumber(e.ci_high) ? -e.ci_high : null,
    isFiniteNumber(e.ci_low) ? -e.ci_low : null,
    (v) => `${formatNumber(v, 1)}%`,
  )
}

function name(e: Estimate): string {
  return e.category ? e.category : 'all products'
}

function DriversFinding({ result }: { result: DriversResult }) {
  const primary = primaryModel(result)
  const elasticities = (primary?.estimates ?? []).filter((e) => e.group === 'own_price')
  if (!primary || elasticities.length === 0) return <>No own-price elasticity could be estimated.</>
  const sorted = [...elasticities].sort((a, b) => a.estimate - b.estimate)
  const most = sorted[0]
  const least = sorted.at(-1)
  if (!most || !least) return null
  return (
    <>
      Price is the main lever. In {primary.model_id}, the model used for decisions, a 1% price cut lifts sales by
      about {cut(most)} for {name(most)}
      {most !== least && (
        <>
          {' '}
          and {cut(least)} for {name(least)}
        </>
      )}
      .
    </>
  )
}

// --- Content -----------------------------------------------------------------------------------

function DriversContent({ result }: { result: DriversResult }) {
  const [view, setView] = useState<View>('corrected')
  const [showTruth, setShowTruth] = useState(true)
  const fitted = okModels(result)
  const hasTruth = fitted.some((m) => m.estimates.some((e) => isFiniteNumber(e.true_value)))
  const visible = fitted.filter((m) => VIEW_MODELS[view].includes(m.model_id))
  const primary = primaryModel(result)
  const labelModel = visible.some((m) => m.model_id === result.primary_model_id)
    ? result.primary_model_id
    : visible.at(-1)?.model_id

  const series: ForestSeries[] = visible.map((m) => ({
    key: m.model_id,
    label: `${m.model_id} ${MODEL_SHORT_NAMES[m.model_id]}`,
    color: MODEL_COLORS[m.model_id],
  }))
  const legend: LegendItem[] = [
    ...series.map((s) => ({ label: s.label, color: s.color, key: 'whisker' as const })),
    ...(hasTruth && showTruth ? [{ label: 'True value (simulator)', color: REFERENCE_INK, key: 'diamond' as const }] : []),
  ]

  const controls = (
    <div className="flex flex-wrap items-center gap-x-6 gap-y-3">
      <ToggleGroup type="single" value={view} onValueChange={(v) => v && setView(v as View)} aria-label="Models shown">
        <ToggleGroupItem value="corrected">Corrected (M2 to M4)</ToggleGroupItem>
        <ToggleGroupItem value="naive">Naive (M0, M1)</ToggleGroupItem>
        <ToggleGroupItem value="all">All models</ToggleGroupItem>
      </ToggleGroup>
      {hasTruth && (
        <Label className="font-normal">
          <Switch checked={showTruth} onCheckedChange={setShowTruth} />
          Show true values
        </Label>
      )}
    </div>
  )

  return (
    <>
      <div className="border-t border-rule px-8 py-4">
        {controls}
        {view === 'naive' && (
          <p className="mt-3 max-w-[80ch] text-[13px] text-muted-ink">
            The naive models read sales as demand and take prices as given. Compare with the corrected view: on sold-out
            days sales understate demand, and prices that react to demand blur the price effect.
          </p>
        )}
      </div>

      <ElasticitySection result={result} visible={visible} series={series} legend={legend} labelModel={labelModel} showTruth={showTruth} />

      <Section
        title="Events, competitors and stock"
        description="Lifts are multiplicative: +25% means 25% more sales than the same day without the event, at the same price. Whiskers are 95% intervals."
      >
        <Legend items={legend} className="mb-6" />
        <div className="grid grid-cols-1 gap-x-12 gap-y-10 xl:grid-cols-2">
          <LiftBlock
            title="Holiday and event lifts"
            visible={visible}
            series={series}
            groups={['event']}
            showTruth={showTruth}
            labelModel={labelModel}
          />
          <div className="flex flex-col gap-10">
            <CrossPriceBlock visible={visible} series={series} showTruth={showTruth} />
            <LiftBlock
              title="Competitor stockouts and own stock"
              description="Competitors out of stock: lift when all competitors are out (share = 1) rather than none. Own stock low: lift on days our stock runs low."
              visible={visible}
              series={series}
              groups={['competitor_stockout', 'own_stock']}
              showTruth={showTruth}
              labelModel={labelModel}
            />
          </div>
        </div>
      </Section>

      <ModelsSection result={result} primaryId={primary?.model_id} />
      {result.notices.length > 0 && (
        <div className="border-t border-rule px-8 py-5">
          <NoticeList notices={result.notices} hideCodes={['simulated_data']} />
        </div>
      )}
    </>
  )
}

function ElasticitySection({
  result,
  visible,
  series,
  legend,
  labelModel,
  showTruth,
}: {
  result: DriversResult
  visible: ModelFit[]
  series: ForestSeries[]
  legend: LegendItem[]
  labelModel: ModelId | undefined
  showTruth: boolean
}) {
  const { rows, points, truths } = useMemo(() => {
    const estimates = visible.flatMap((m) =>
      m.estimates.filter((e) => e.group === 'own_price').map((e) => ({ model: m.model_id, e })),
    )
    const categoryRows: ForestRow[] = []
    const seen = new Set<string>()
    for (const { e } of estimates) {
      const key = rowKeyOf(e)
      if (!seen.has(key)) {
        seen.add(key)
        categoryRows.push({ key, label: e.category ?? 'All products (pooled)' })
      }
    }
    // The pooled row (M0) goes first, the categories after it.
    categoryRows.sort((a, b) => Number(b.key === 'all') - Number(a.key === 'all'))
    const pts: ForestPoint[] = estimates.map(({ model, e }) => ({
      row: rowKeyOf(e),
      series: model,
      estimate: e.estimate,
      lo: e.ci_low,
      hi: e.ci_high,
    }))
    const truth = new Map<string, number>()
    for (const { e } of estimates) if (isFiniteNumber(e.true_value)) truth.set(rowKeyOf(e), e.true_value)
    return { rows: categoryRows, points: pts, truths: truth }
  }, [visible])

  const tableRows = points.map((p) => ({ ...p, label: rows.find((r) => r.key === p.row)?.label ?? p.row, truth: truths.get(p.row) }))

  return (
    <Section
      title="Own-price elasticity by category"
      description={
        <>
          ε is the % change in sales for a 1% change in our price. Left of the dashed line (ε below -1) demand is elastic:
          a price cut raises revenue. {result.is_simulated && 'Diamonds mark the true values the simulator used.'}
        </>
      }
    >
      <Figure
        label="Own-price elasticity by category and model"
        legend={<Legend items={legend} />}
        table={{
          columns: [
            { header: 'Category', cell: (r) => r.label },
            { header: 'Model', cell: (r) => r.series },
            { header: 'Elasticity (95% interval)', numeric: true, cell: (r) => formatInterval(r.estimate, r.lo, r.hi, 2) },
            { header: 'True value', numeric: true, cell: (r) => (isFiniteNumber(r.truth) ? fmt2(r.truth) : MISSING) },
          ],
          rows: tableRows,
          rowKey: (r) => `${r.row}-${r.series}`,
        }}
      >
        <ForestPlot
          rows={rows}
          series={series}
          points={points}
          truths={showTruth ? truths : undefined}
          reference={{ value: -1, label: 'unit elastic (-1)' }}
          format={fmt2}
          tickFormat={numberTickFormatter}
          labelSeries={labelModel}
          axisLabel="Elasticity ε"
        />
      </Figure>
    </Section>
  )
}

function LiftBlock({
  title,
  description,
  visible,
  series,
  groups,
  showTruth,
  labelModel,
}: {
  title: string
  description?: string
  visible: ModelFit[]
  series: ForestSeries[]
  groups: Estimate['group'][]
  showTruth: boolean
  labelModel: ModelId | undefined
}) {
  const estimates = visible.flatMap((m) => m.estimates.filter((e) => groups.includes(e.group)).map((e) => ({ model: m.model_id, e })))
  if (estimates.length === 0) {
    return (
      <Block title={title} description={description}>
        <p className="text-[13px] text-muted-ink">No model in this view estimates these effects for this dataset.</p>
      </Block>
    )
  }
  // Order rows by the labelled model's lift, largest first.
  const order = new Map<string, number>()
  for (const { model, e } of estimates) if (model === labelModel) order.set(e.term, liftOf(e).value)
  const rows: ForestRow[] = []
  for (const { e } of estimates) if (!rows.some((r) => r.key === e.term)) rows.push({ key: e.term, label: e.label })
  rows.sort((a, b) => (order.get(b.key) ?? -Infinity) - (order.get(a.key) ?? -Infinity))

  const points: ForestPoint[] = estimates.map(({ model, e }) => {
    const lift = liftOf(e)
    return { row: e.term, series: model, estimate: lift.value, lo: lift.lo, hi: lift.hi }
  })
  const truths = new Map<string, number>()
  for (const { e } of estimates) {
    if (isFiniteNumber(e.true_value)) truths.set(e.term, 100 * (Math.exp(e.true_value) - 1))
  }

  return (
    <Block title={title} description={description}>
      <Figure
        label={title}
        table={{
          columns: [
            { header: 'Effect', cell: (p) => rows.find((r) => r.key === p.row)?.label ?? p.row },
            { header: 'Model', cell: (p) => p.series },
            { header: 'Lift (95% interval)', numeric: true, cell: (p) => formatInterval(p.estimate, p.lo, p.hi, fmtPct) },
            { header: 'True', numeric: true, cell: (p) => (truths.has(p.row) ? fmtPct(truths.get(p.row) ?? 0) : MISSING) },
          ],
          rows: points,
          rowKey: (p) => `${p.row}-${p.series}`,
        }}
      >
        <ForestPlot
          rows={rows}
          series={series}
          points={points}
          truths={showTruth ? truths : undefined}
          reference={{ value: 0, label: 'no effect' }}
          format={fmtPct}
          labelWidth={190}
          axisLabel="Lift in sales"
        />
      </Figure>
    </Block>
  )
}

function CrossPriceBlock({
  visible,
  series,
  showTruth,
}: {
  visible: ModelFit[]
  series: ForestSeries[]
  showTruth: boolean
}) {
  const estimates = visible.flatMap((m) => m.estimates.filter((e) => e.group === 'cross_price').map((e) => ({ model: m.model_id, e })))
  const title = 'Competitor price effect (cross-elasticity κ)'
  const description =
    'The % change in our sales for a 1% rise in the cheapest in-stock competitor price. Positive: their price rises send customers to us.'
  if (estimates.length === 0) {
    return (
      <Block title={title} description={description}>
        <p className="text-[13px] text-muted-ink">Not estimated: this dataset has no competitor prices, or no model in this view uses them.</p>
      </Block>
    )
  }
  const rows: ForestRow[] = []
  for (const { e } of estimates) {
    const key = rowKeyOf(e)
    if (!rows.some((r) => r.key === key)) rows.push({ key, label: e.category ?? 'All products' })
  }
  const points: ForestPoint[] = estimates.map(({ model, e }) => ({
    row: rowKeyOf(e),
    series: model,
    estimate: e.estimate,
    lo: e.ci_low,
    hi: e.ci_high,
  }))
  const truths = new Map<string, number>()
  for (const { e } of estimates) if (isFiniteNumber(e.true_value)) truths.set(rowKeyOf(e), e.true_value)

  return (
    <Block title={title} description={description}>
      <Figure
        label={title}
        table={{
          columns: [
            { header: 'Category', cell: (p) => rows.find((r) => r.key === p.row)?.label ?? p.row },
            { header: 'Model', cell: (p) => p.series },
            { header: 'κ (95% interval)', numeric: true, cell: (p) => formatInterval(p.estimate, p.lo, p.hi, 2) },
          ],
          rows: points,
          rowKey: (p) => `${p.row}-${p.series}`,
        }}
      >
        <ForestPlot
          rows={rows}
          series={series}
          points={points}
          truths={showTruth ? truths : undefined}
          reference={{ value: 0, label: 'no effect' }}
          format={fmt2}
          tickFormat={numberTickFormatter}
          labelWidth={170}
          axisLabel="Cross-elasticity κ"
        />
      </Figure>
    </Block>
  )
}

// --- Model table -------------------------------------------------------------------------------

function ModelsSection({ result, primaryId }: { result: DriversResult; primaryId: ModelId | undefined }) {
  const fitted = okModels(result)
  const [detailModel, setDetailModel] = useState<ModelId | undefined>(primaryId ?? fitted[0]?.model_id)
  const detail = result.models.find((m) => m.model_id === detailModel)

  const columns: Column<ModelFit>[] = [
    {
      header: 'Model',
      cell: (m) => (
        <span className="flex items-center gap-2">
          <span className="size-2.5 shrink-0 rounded-full" style={{ background: MODEL_COLORS[m.model_id] }} aria-hidden />
          <span className="font-medium">{m.model_id}</span>
          <span>{m.name}</span>
          {m.model_id === result.primary_model_id && <Badge variant="signal">used for decisions</Badge>}
        </span>
      ),
    },
    { header: 'Method', cell: (m) => <span className="block max-w-[44ch] text-ink-2">{m.method}</span> },
    {
      header: 'Status',
      cell: (m) => (
        <span className="flex flex-col gap-0.5">
          <Badge variant={m.status === 'ok' ? 'good' : m.status === 'skipped' ? 'secondary' : 'critical'}>
            {m.status === 'ok' ? 'Fitted' : m.status === 'skipped' ? 'Skipped' : 'Failed'}
          </Badge>
          {m.status_reason && <span className="max-w-[30ch] text-xs text-muted-ink">{m.status_reason}</span>}
        </span>
      ),
    },
    { header: 'Observations', numeric: true, cell: (m) => formatInt(m.n_obs) },
    { header: 'Parameters', numeric: true, cell: (m) => formatInt(m.n_params) },
    { header: 'AIC', numeric: true, cell: (m) => formatInt(m.aic) },
    { header: 'Fit time', numeric: true, cell: (m) => formatSeconds(m.fit_seconds) },
  ]

  const estimateColumns: Column<Estimate>[] = [
    { header: 'Term', cell: (e) => e.label },
    {
      header: 'Estimate (95% interval)',
      numeric: true,
      cell: (e) => <EstimateText value={e.estimate} lo={e.ci_low} hi={e.ci_high} format={3} />,
    },
    { header: 'Std. error', numeric: true, cell: (e) => formatNumber(e.std_error, 3) },
    { header: 'p-value', numeric: true, cell: (e) => formatPValue(e.p_value) },
    {
      header: 'As lift',
      numeric: true,
      cell: (e) => (isFiniteNumber(e.effect_pct) ? formatInterval(e.effect_pct, e.effect_pct_ci_low, e.effect_pct_ci_high, fmtPct) : MISSING),
    },
    { header: 'True value', numeric: true, cell: (e) => formatNumber(e.true_value, 3) },
  ]

  return (
    <Section
      title="Models"
      description="The ladder from naive to corrected. What-if and Best price use the most complete model that fitted."
    >
      <DataTable columns={columns} rows={result.models} rowKey={(m) => m.model_id} caption="Fitted models" />
      {detail && (
        <div className="mt-8 flex flex-col gap-3">
          <div className="flex flex-wrap items-center gap-3">
            <h3 className="text-[13px] font-semibold text-ink">Every estimate of</h3>
            <Select value={detailModel} onValueChange={(v) => setDetailModel(v as ModelId)}>
              <SelectTrigger size="sm" aria-label="Model for the estimates table">
                <SelectValue />
              </SelectTrigger>
              <SelectContent>
                {fitted.map((m) => (
                  <SelectItem key={m.model_id} value={m.model_id}>
                    {m.model_id} {m.name}
                  </SelectItem>
                ))}
              </SelectContent>
            </Select>
          </div>
          <DataTable columns={estimateColumns} rows={detail.estimates} rowKey={(e) => e.term} maxHeight={420} caption={`Estimates of ${detail.model_id}`} />
        </div>
      )}
    </Section>
  )
}
