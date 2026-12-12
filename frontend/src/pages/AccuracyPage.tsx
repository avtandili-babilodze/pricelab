/**
 * Accuracy: a time-split backtest. Train on everything before the test window, forecast the
 * window, compare with what happened.
 *
 *   WAPE = Σ|actual - predicted| / Σ actual        (share of volume missed)
 *   bias = Σ(predicted - actual) / Σ actual        (positive = over-forecast)
 *   coverage_q = share of actual values inside the q prediction interval (should be about q)
 */
import { useState } from 'react'

import type { AccuracyRequest } from '@/api/endpoints'
import { useAnalysisRun } from '@/api/jobs'
import { useAnalysis } from '@/api/queries'
import type { AccuracyResult, ForecastMetrics } from '@/api/schema.gen'
import { AnalysisFrame } from '@/components/common/AnalysisFrame'
import { NoticeList } from '@/components/common/Notices'
import { Block, Section } from '@/components/common/Page'
import { SliderSetting } from '@/components/common/Settings'
import { CoverageChart, FeatureImportanceChart, PredVsActualChart } from '@/components/charts/AccuracyCharts'
import { predVsActualLegend } from '@/components/charts/legends'
import { DataTable, Figure, type Column } from '@/components/charts/Figure'
import { Legend } from '@/components/charts/Legend'
import { ToggleGroup, ToggleGroupItem } from '@/components/ui/toggle-group'
import { useCurrentDataset } from '@/lib/dataset-context'
import { formatDate, formatDateRange, formatInt, formatNumber, formatPct, formatSignedPct } from '@/lib/format'
import { FORECAST_MODEL_COLORS, FORECAST_MODEL_PROSE } from '@/lib/vocabulary'

const DEFAULTS: Required<AccuracyRequest> = { holdout_weeks: 8, rolling_origins: 1, glm_model: 'M2' }

export default function AccuracyPage() {
  const dataset = useCurrentDataset()
  const query = useAnalysis(dataset.id, 'accuracy')
  const run = useAnalysisRun(dataset.id, 'accuracy', dataset)
  const [config, setConfig] = useState(DEFAULTS)

  return (
    <AnalysisFrame
      kind="accuracy"
      dataset={dataset}
      query={query}
      run={run}
      config={config}
      settings={
        <div className="flex flex-col gap-5">
          <SliderSetting
            label="Test window"
            value={config.holdout_weeks}
            display={`${config.holdout_weeks} weeks`}
            min={2}
            max={26}
            onChange={(v) => setConfig({ ...config, holdout_weeks: v })}
          />
          <SliderSetting
            label="Rolling origins"
            value={config.rolling_origins}
            min={1}
            max={4}
            onChange={(v) => setConfig({ ...config, rolling_origins: v })}
            help="More origins: several successive test windows, a steadier estimate of accuracy."
          />
          <div className="flex items-center justify-between gap-3 text-[13px]">
            <span className="font-medium text-ink-2">Regression model</span>
            <ToggleGroup
              type="single"
              value={config.glm_model}
              onValueChange={(v) => v && setConfig({ ...config, glm_model: v as 'M1' | 'M2' })}
              aria-label="Regression model"
            >
              <ToggleGroupItem value="M1">M1</ToggleGroupItem>
              <ToggleGroupItem value="M2">M2</ToggleGroupItem>
            </ToggleGroup>
          </div>
        </div>
      }
      question="How accurate are the forecasts?"
      finding={(result) => <AccuracyFinding result={result} />}
      meta={(result) =>
        `Trained ${formatDateRange(result.train_start, result.train_end)}; tested ${formatDateRange(result.test_start, result.test_end)}.`
      }
      emptyText="Holds out the most recent weeks, fits a seasonal-naive baseline, the regression (GLM) and LightGBM on the rest, and scores their forecasts of the held-out weeks."
      runLabel="Run the backtest"
      explainPage="accuracy"
      simulated={dataset.capabilities.has_truth}
    >
      {(result) => <AccuracyContent result={result} />}
    </AnalysisFrame>
  )
}

function AccuracyFinding({ result }: { result: AccuracyResult }) {
  const ranked = [...result.metrics].sort((a, b) => a.wape - b.wape)
  const [best, ...rest] = ranked
  const glm = result.metrics.find((m) => m.model_id === 'glm')
  if (!best) return null
  const others = rest.map((m) => `${formatPct(m.wape, 1)} for ${FORECAST_MODEL_PROSE[m.model_id]}`).join(' and ')
  return (
    <>
      On the held-out weeks {FORECAST_MODEL_PROSE[best.model_id]} misses the least volume: WAPE {formatPct(best.wape, 1)}
      {others && <>, against {others}</>}.
      {glm?.coverage_95 !== null && glm?.coverage_95 !== undefined && (
        <> The regression's 95% intervals cover {formatPct(glm.coverage_95, 1)} of outcomes.</>
      )}
    </>
  )
}

function strongIf(on: boolean, text: string) {
  return <span className={on ? 'font-semibold' : undefined}>{text}</span>
}

function AccuracyContent({ result }: { result: AccuracyResult }) {
  const labels = new Map(result.metrics.map((m) => [m.model_id, m.label]))
  const best = (key: 'wape' | 'rmse' | 'mae') => Math.min(...result.metrics.map((m) => m[key]))

  const columns: Column<ForecastMetrics>[] = [
    {
      header: 'Model',
      cell: (m) => (
        <span className="flex items-center gap-2">
          <span className="size-2.5 shrink-0 rounded-full" style={{ background: FORECAST_MODEL_COLORS[m.model_id] }} aria-hidden />
          {m.label}
        </span>
      ),
    },
    { header: 'WAPE', numeric: true, cell: (m) => strongIf(m.wape === best('wape'), formatPct(m.wape, 1)) },
    { header: 'RMSE', numeric: true, cell: (m) => strongIf(m.rmse === best('rmse'), formatNumber(m.rmse, 2)) },
    { header: 'MAE', numeric: true, cell: (m) => strongIf(m.mae === best('mae'), formatNumber(m.mae, 2)) },
    { header: 'Bias', numeric: true, cell: (m) => formatSignedPct(m.bias, 1) },
    { header: '80% interval covers', numeric: true, cell: (m) => formatPct(m.coverage_80, 1) },
    { header: '95% interval covers', numeric: true, cell: (m) => formatPct(m.coverage_95, 1) },
    { header: 'Forecasts', numeric: true, cell: (m) => formatInt(m.n_test) },
  ]

  return (
    <>
      {result.notices.length > 0 && (
        <div className="border-t border-rule px-8 py-4">
          <NoticeList notices={result.notices} />
        </div>
      )}
      <Section
        title="Model comparison"
        description="Scores on product-day forecasts in the test window. Bold marks the best in each error column. Bias above zero means over-forecasting."
      >
        <DataTable columns={columns} rows={result.metrics} rowKey={(m) => m.model_id} caption="Backtest metrics" />
      </Section>

      <Section
        title="Predicted against actual"
        description={`Total units per day over all products, ${formatDate(result.test_start)} to ${formatDate(result.test_end)}.`}
      >
        <Figure
          label="Predicted and actual daily totals"
          legend={<Legend items={predVsActualLegend(labels)} />}
          table={{
            columns: [
              { header: 'Date', cell: (p) => formatDate(p.date) },
              { header: 'Actual', numeric: true, cell: (p) => formatNumber(p.actual, 0) },
              { header: labels.get('seasonal_naive') ?? 'Seasonal naive', numeric: true, cell: (p) => formatNumber(p.seasonal_naive, 0) },
              { header: labels.get('glm') ?? 'GLM', numeric: true, cell: (p) => formatNumber(p.glm, 0) },
              { header: labels.get('lightgbm') ?? 'LightGBM', numeric: true, cell: (p) => formatNumber(p.lightgbm, 0) },
            ],
            rows: result.daily_totals,
            rowKey: (p) => p.date,
          }}
        >
          <PredVsActualChart points={result.daily_totals} labels={labels} />
        </Figure>
      </Section>

      <Section title="Uncertainty and what the models use">
        <div className="grid grid-cols-1 gap-x-14 gap-y-10 xl:grid-cols-2">
          <Block
            title="Interval coverage against nominal"
            description="An honest 95% interval contains the actual value about 95% of the time. Too low: the model is overconfident."
          >
            <CoverageChart metrics={result.metrics} />
          </Block>
          <Block
            title="LightGBM feature importance"
            description="Share of total split gain. It shows what the model leans on, not how much a price change moves sales: that is what the regression's coefficients are for."
          >
            <FeatureImportanceChart features={result.feature_importance} />
          </Block>
        </div>
      </Section>

      {result.notes.length > 0 && (
        <Section title="Reading the comparison">
          <div className="flex max-w-[78ch] flex-col gap-3 text-[14px] leading-relaxed text-ink-2">
            {result.notes.map((note) => (
              <p key={note}>{note}</p>
            ))}
          </div>
        </Section>
      )}
    </>
  )
}
