/**
 * Competitor forecast: the reverse direction. Will competitor k discount category c in each of
 * the coming weeks, and how deep? Plus what drives their discounts and an honest backtest
 * (AUC, Brier score, calibration) against naive baselines.
 *
 *   AUC   = P(score of a random positive > score of a random negative); 0.5 is guessing.
 *   Brier = mean (p - y)^2 over forecasts p and outcomes y in {0, 1}; lower is better.
 */
import { Telescope, Upload } from 'lucide-react'
import { useState } from 'react'
import { Link } from 'react-router'

import type { CompetitorForecastRequest } from '@/api/endpoints'
import { useAnalysisRun } from '@/api/jobs'
import { useAnalysis } from '@/api/queries'
import type { ClassifierMetrics, CompetitorForecastResult, DatasetSummary, DiscountForecastCell } from '@/api/schema.gen'
import { AnalysisFrame } from '@/components/common/AnalysisFrame'
import { NoticeList } from '@/components/common/Notices'
import { Block, PageHeader, PageSheet, Section } from '@/components/common/Page'
import { SliderSetting } from '@/components/common/Settings'
import { EmptyState } from '@/components/common/States'
import { CalibrationChart } from '@/components/charts/CalibrationChart'
import { DiscountHeatmap, type HeatMetric } from '@/components/charts/DiscountHeatmap'
import { DataTable, Figure, type Column } from '@/components/charts/Figure'
import { ForestPlot } from '@/components/charts/ForestPlot'
import { Legend } from '@/components/charts/Legend'
import { Badge } from '@/components/ui/badge'
import { Button } from '@/components/ui/button'
import { ToggleGroup, ToggleGroupItem } from '@/components/ui/toggle-group'
import { useCurrentDataset } from '@/lib/dataset-context'
import { formatDate, formatInt, formatNumber, formatPct, formatSigned, MISSING, ppTickFormatter } from '@/lib/format'
import { CLASSIFIER_COLORS } from '@/lib/vocabulary'

const DEFAULTS: Required<CompetitorForecastRequest> = { horizon_weeks: 2, discount_threshold: 0.2, holdout_weeks: 12 }

export default function CompetitorsPage() {
  const dataset = useCurrentDataset()
  // Without competitor prices there is nothing to run: say so instead of offering a Run button.
  if (!dataset.capabilities.has_competitors) return <NoCompetitorData dataset={dataset} />
  return <CompetitorForecast dataset={dataset} />
}

function NoCompetitorData({ dataset }: { dataset: DatasetSummary }) {
  return (
    <PageSheet>
      <PageHeader question="When will competitors discount?" simulated={dataset.capabilities.has_truth} />
      <div className="border-t border-rule px-8">
        <EmptyState
          icon={<Telescope />}
          title="No competitor data to forecast"
          action={
            <Button variant="outline" asChild>
              <Link to="/data">
                <Upload /> Upload competitor prices
              </Link>
            </Button>
          }
        >
          This dataset has no competitor prices, so there is nothing to forecast here. Everything else in PriceLab still
          works: the demand models simply leave out their competitor terms. To use this page, upload a competitor_prices
          table (one row per competitor, product and day) together with your sales.
        </EmptyState>
      </div>
    </PageSheet>
  )
}

/** A depth effect (a share, 0.053) in percentage points: "+5.3" (the axis names the unit). */
const formatPp = (v: number) => formatSigned(v * 100, 1)

function CompetitorForecast({ dataset }: { dataset: DatasetSummary }) {
  const query = useAnalysis(dataset.id, 'competitor_forecast')
  const run = useAnalysisRun(dataset.id, 'competitor_forecast', dataset)
  const [config, setConfig] = useState(DEFAULTS)

  return (
    <AnalysisFrame
      kind="competitor_forecast"
      dataset={dataset}
      query={query}
      run={run}
      config={config}
      settings={
        <div className="flex flex-col gap-5">
          <SliderSetting
            label="Weeks ahead"
            value={config.horizon_weeks}
            min={1}
            max={8}
            onChange={(v) => setConfig({ ...config, horizon_weeks: v })}
          />
          <SliderSetting
            label="Counts as a discount from"
            value={Math.round(config.discount_threshold * 100)}
            display={`${Math.round(config.discount_threshold * 100)}% off`}
            min={1}
            max={50}
            onChange={(v) => setConfig({ ...config, discount_threshold: v / 100 })}
          />
          <SliderSetting
            label="Backtest window"
            value={config.holdout_weeks}
            display={`${config.holdout_weeks} weeks`}
            min={4}
            max={52}
            onChange={(v) => setConfig({ ...config, holdout_weeks: v })}
          />
        </div>
      }
      question="When will competitors discount?"
      finding={(result) => <ForecastFinding result={result} />}
      emptyText="Learns when each competitor discounts each category (ahead of events, after our discounts, when their stock is high) and forecasts the coming weeks. Needs competitor prices."
      runLabel="Forecast competitors"
      explainPage="competitor_forecast"
      explainable={(result) => result.available}
      simulated={dataset.capabilities.has_truth}
    >
      {(result) => <ForecastContent result={result} />}
    </AnalysisFrame>
  )
}

function topCell(cells: readonly DiscountForecastCell[]): DiscountForecastCell | undefined {
  return [...cells].sort((a, b) => b.probability - a.probability)[0]
}

function ForecastFinding({ result }: { result: CompetitorForecastResult }) {
  if (!result.available) return null
  const top = topCell(result.forecast)
  const chosen = result.metrics.find((m) => m.model_id === result.chosen_model)
  if (!top) return null
  return (
    <>
      Most likely next: {top.competitor} discounting {top.category} in the week of {formatDate(top.week_start)} (
      {formatPct(top.probability, 0)}, against a usual {formatPct(top.base_rate, 0)}).
      {chosen && chosen.auc !== null && (
        <>
          {' '}
          In the backtest the forecast ranks discount weeks correctly {formatPct(chosen.auc, 0)} of the time (AUC).
        </>
      )}
    </>
  )
}

function ForecastContent({ result }: { result: CompetitorForecastResult }) {
  const [metric, setMetric] = useState<HeatMetric>('probability')

  if (!result.available) {
    return (
      <div className="border-t border-rule px-8">
        <EmptyState icon={<Telescope />} title="No competitor data to forecast">
          {result.unavailable_reason ?? 'This dataset has no competitor prices.'} Everything else in PriceLab still works:
          the demand models simply drop their competitor terms.
        </EmptyState>
      </div>
    )
  }

  const labels = new Map(result.metrics.map((m) => [m.model_id, m.label]))
  const cellColumns: Column<DiscountForecastCell>[] = [
    { header: 'Week of', cell: (c) => formatDate(c.week_start) },
    { header: 'Competitor', cell: (c) => c.competitor },
    { header: 'Category', cell: (c) => c.category },
    { header: 'Chance of discount', numeric: true, cell: (c) => formatPct(c.probability, 1) },
    { header: 'Base rate', numeric: true, cell: (c) => formatPct(c.base_rate, 1) },
    { header: 'Expected depth', numeric: true, cell: (c) => formatPct(c.expected_depth, 1) },
  ]

  return (
    <>
      <Section
        title="Discount outlook"
        description={`The chance that each competitor discounts at least one product of the category (${formatPct(result.config.discount_threshold, 0)} off or more) in each coming week, from ${formatDate(result.as_of)}.`}
      >
        <Figure
          label="Competitor discount forecast"
          controls={
            <ToggleGroup type="single" value={metric} onValueChange={(v) => v && setMetric(v as HeatMetric)} aria-label="Heatmap shows">
              <ToggleGroupItem value="probability">Chance</ToggleGroupItem>
              <ToggleGroupItem value="expected_depth">Expected depth</ToggleGroupItem>
            </ToggleGroup>
          }
          table={{ columns: cellColumns, rows: result.forecast, rowKey: (c) => `${c.week_start}-${c.competitor}-${c.category}` }}
        >
          <DiscountHeatmap cells={result.forecast} metric={metric} />
        </Figure>
      </Section>

      <Section
        title="What drives their discounts"
        description="Regression of competitor discount depth on its drivers, in percentage points of depth per unit of the driver (+5 pp: a 20% discount becomes 25%). Positive: more of this, deeper discounts. Whiskers are 95% intervals."
      >
        <ForestPlot
          rows={result.drivers.map((d) => ({ key: d.term, label: d.label }))}
          series={[{ key: 'Estimate', label: 'Estimate', color: 'var(--series-1)' }]}
          points={result.drivers.map((d) => ({ row: d.term, series: 'Estimate', estimate: d.estimate, lo: d.ci_low, hi: d.ci_high }))}
          reference={{ value: 0, label: 'no effect' }}
          format={formatPp}
          tickFormat={ppTickFormatter}
          labelSeries="Estimate"
          labelWidth={270}
          axisLabel="Effect on discount depth (pp = percentage points)"
        />
      </Section>

      <Section
        title="Backtest"
        description={`Forecasts made on the last ${result.config.holdout_weeks} weeks of history, scored against what happened, next to two naive baselines.`}
      >
        <div className="grid grid-cols-1 gap-x-12 gap-y-10 min-[1400px]:grid-cols-[minmax(0,1fr)_400px]">
          <Block title="Scores" description="AUC: how well the forecast ranks discount weeks above quiet ones (0.5 = guessing, 1 = perfect). Brier: mean squared error of the probabilities (lower is better).">
            <MetricsTable metrics={result.metrics} chosen={result.chosen_model} />
            {result.notes.length > 0 && (
              <ul className="mt-2 flex flex-col gap-1.5 text-[13px] text-ink-2">
                {result.notes.map((note) => (
                  <li key={note}>{note}</li>
                ))}
              </ul>
            )}
          </Block>
          <Block
            title="Calibration"
            description="When the model says 30%, does it happen 30% of the time? Points on the dashed diagonal are perfectly calibrated."
          >
            <Legend
              items={[
                ...[...new Set(result.calibration.map((b) => b.model_id))].map((m) => ({
                  label: labels.get(m) ?? m,
                  color: CLASSIFIER_COLORS[m],
                  key: 'dot' as const,
                })),
                { label: 'Perfect calibration', color: 'var(--muted-ink)', key: 'dashed' as const },
              ]}
            />
            <CalibrationChart bins={result.calibration} labels={labels} />
          </Block>
        </div>
      </Section>
      {result.notices.length > 0 && (
        <div className="border-t border-rule px-8 py-5">
          <NoticeList notices={result.notices} />
        </div>
      )}
    </>
  )
}

function baseline(m: ClassifierMetrics): boolean {
  return m.model_id === 'base_rate' || m.model_id === 'last_year'
}

function MetricsTable({ metrics, chosen }: { metrics: ClassifierMetrics[]; chosen: CompetitorForecastResult['chosen_model'] }) {
  const bestBrier = Math.min(...metrics.map((m) => m.brier))
  const columns: Column<ClassifierMetrics>[] = [
    {
      header: 'Model',
      cell: (m) => (
        <span className="flex items-center gap-2">
          <span className="size-2.5 shrink-0 rounded-full" style={{ background: CLASSIFIER_COLORS[m.model_id] }} aria-hidden />
          <span className={baseline(m) ? 'text-ink-2' : 'font-medium'}>{m.label}</span>
          {baseline(m) && <Badge variant="outline">baseline</Badge>}
          {m.model_id === chosen && <Badge variant="signal">used for the forecast</Badge>}
        </span>
      ),
    },
    {
      header: 'AUC',
      numeric: true,
      cell: (m) => (
        <span className="flex items-center justify-end gap-2">
          <AucBar auc={m.auc} />
          {formatNumber(m.auc, 2)}
        </span>
      ),
    },
    {
      header: 'Brier',
      numeric: true,
      cell: (m) => <span className={m.brier === bestBrier ? 'font-semibold' : undefined}>{formatNumber(m.brier, 3)}</span>,
    },
    { header: 'Log loss', numeric: true, cell: (m) => formatNumber(m.log_loss, 3) },
    { header: 'Discount rate', numeric: true, cell: (m) => formatPct(m.positive_rate, 0) },
    { header: 'Forecasts', numeric: true, cell: (m) => formatInt(m.n_test) },
  ]
  return <DataTable columns={columns} rows={metrics} rowKey={(m) => m.model_id} caption="Backtest scores" />
}

/** AUC on its meaningful range, 0.5 (guessing) to 1 (perfect), as a meter. */
function AucBar({ auc }: { auc: number | null }) {
  if (auc === null) return <span className="text-faint-ink">{MISSING}</span>
  const share = Math.max(0, Math.min(1, (auc - 0.5) / 0.5))
  return (
    <span className="h-1.5 w-16 overflow-hidden rounded-full bg-signal/15" aria-hidden>
      <span className="block h-full rounded-full bg-signal" style={{ width: `${share * 100}%` }} />
    </span>
  )
}
