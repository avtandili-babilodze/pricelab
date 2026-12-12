/**
 * Validation (simulated data only): does the method find the truth?
 *
 * Two pieces of evidence. On this dataset: each model's estimate next to the true value the
 * simulator used. Over many re-simulated markets (Monte Carlo): for each estimator θ̂ of a true θ,
 *
 *   bias     = mean(θ̂ - θ)
 *   RMSE     = sqrt(mean((θ̂ - θ)^2))
 *   coverage = share of runs whose 95% interval contains θ   (should be close to 0.95)
 *
 * in scenarios built to fool the naive models (stockouts hide demand; prices react to demand).
 */
import { CircleCheck, CircleX, FlaskConical, MinusCircle } from 'lucide-react'
import { useState } from 'react'
import { Link } from 'react-router'

import type { ValidationRequest } from '@/api/endpoints'
import { useAnalysisRun } from '@/api/jobs'
import { useAnalysis } from '@/api/queries'
import type { MonteCarloRow, MonteCarloSummary, TruthComparison, ValidationResult } from '@/api/schema.gen'
import { AnalysisFrame } from '@/components/common/AnalysisFrame'
import { NoticeList } from '@/components/common/Notices'
import { PageHeader, PageSheet, Section } from '@/components/common/Page'
import { CheckboxGroup, SliderSetting } from '@/components/common/Settings'
import { EmptyState } from '@/components/common/States'
import { DataTable, Figure, type Column } from '@/components/charts/Figure'
import { ForestPlot, type ForestPoint } from '@/components/charts/ForestPlot'
import { Legend } from '@/components/charts/Legend'
import { Badge } from '@/components/ui/badge'
import { Button } from '@/components/ui/button'
import { Input } from '@/components/ui/input'
import { ToggleGroup, ToggleGroupItem } from '@/components/ui/toggle-group'
import { datasetPath, useCurrentDataset } from '@/lib/dataset-context'
import { formatInt, formatInterval, formatNumber, formatPct, formatSigned, numberTickFormatter } from '@/lib/format'
import { cn, isFiniteNumber } from '@/lib/utils'
import { MODEL_COLORS, MODEL_IDS, MODEL_SHORT_NAMES, REFERENCE_INK } from '@/lib/vocabulary'

type Scenario = MonteCarloRow['scenario']

const SCENARIO_LABELS: Record<Scenario, string> = {
  censoring: 'Stockouts hide demand',
  endogeneity: 'Price reacts to demand',
  combined: 'Both at once',
}

const DEFAULTS: Required<ValidationRequest> = {
  n_markets: 100,
  n_products: 60,
  n_days: 365,
  seed: 1,
  scenarios: ['censoring', 'endogeneity'],
  models: [...MODEL_IDS],
}

export default function ValidationPage() {
  const dataset = useCurrentDataset()
  if (!dataset.capabilities.has_truth) {
    return (
      <PageSheet>
        <PageHeader question="Does the method find the truth?" />
        <div className="border-t border-rule px-8">
          <EmptyState
            icon={<FlaskConical />}
            title="Validation needs simulated data"
            action={
              <Button asChild>
                <Link to="/data?source=simulate">Simulate a market</Link>
              </Button>
            }
          >
            Only a simulated market has known true parameters to check the estimates against. Real data has no answer key:
            its checks are on the{' '}
            <Link className="text-signal underline-offset-4 hover:underline" to={datasetPath(dataset.id, 'accuracy')}>
              Accuracy
            </Link>{' '}
            page.
          </EmptyState>
        </div>
      </PageSheet>
    )
  }
  return <ValidationAnalysis />
}

function ValidationAnalysis() {
  const dataset = useCurrentDataset()
  const query = useAnalysis(dataset.id, 'validation')
  const run = useAnalysisRun(dataset.id, 'validation', dataset)
  const [config, setConfig] = useState(DEFAULTS)

  return (
    <AnalysisFrame
      kind="validation"
      dataset={dataset}
      query={query}
      run={run}
      config={config}
      settings={<ValidationSettings value={config} onChange={setConfig} />}
      question="Does the method find the truth?"
      finding={(result) => <ValidationFinding result={result} />}
      meta={(result) =>
        `${formatInt(result.config.n_markets)} simulated markets per scenario, ${formatInt(result.config.n_products)} products and ${formatInt(result.config.n_days)} days each, seed ${result.config.seed}.`
      }
      emptyText="Compares every model's estimates with the true values of this market, then re-simulates many markets in scenarios built to fool the naive models and measures each model's bias and interval coverage. This is the Monte Carlo check: like verifying a game's return-to-player over millions of simulated rounds."
      runLabel="Run validation"
      simulated
    >
      {(result) => <ValidationContent result={result} />}
    </AnalysisFrame>
  )
}

function ValidationSettings({
  value,
  onChange,
}: {
  value: Required<ValidationRequest>
  onChange: (next: Required<ValidationRequest>) => void
}) {
  return (
    <div className="flex flex-col gap-5">
      <SliderSetting
        label="Markets per scenario"
        value={value.n_markets}
        min={5}
        max={500}
        step={5}
        onChange={(v) => onChange({ ...value, n_markets: v })}
        help="More markets: tighter bias and coverage estimates, longer run."
      />
      <SliderSetting label="Products per market" value={value.n_products} min={12} max={400} step={4} onChange={(v) => onChange({ ...value, n_products: v })} />
      <SliderSetting label="Days per market" value={value.n_days} min={120} max={1460} step={5} onChange={(v) => onChange({ ...value, n_days: v })} />
      <div className="flex items-center justify-between gap-3 text-[13px]">
        <span className="font-medium text-ink-2">Seed</span>
        <Input
          type="number"
          className="h-8 w-28"
          min={0}
          value={value.seed}
          onChange={(e) => {
            const seed = Math.round(Number(e.target.value))
            if (Number.isFinite(seed) && seed >= 0) onChange({ ...value, seed })
          }}
          aria-label="Seed"
        />
      </div>
      <CheckboxGroup
        legend="Scenarios"
        options={(Object.keys(SCENARIO_LABELS) as Scenario[]).map((key) => ({ value: key, label: SCENARIO_LABELS[key] }))}
        value={value.scenarios}
        onChange={(scenarios) => onChange({ ...value, scenarios })}
      />
      <CheckboxGroup
        legend="Models"
        options={MODEL_IDS.map((id) => ({ value: id, label: `${id} ${MODEL_SHORT_NAMES[id]}` }))}
        value={value.models}
        onChange={(models) => onChange({ ...value, models })}
      />
    </div>
  )
}

function ValidationFinding({ result }: { result: ValidationResult }) {
  const passed = result.checks.filter((c) => c.passed).length
  const unbiased = result.summary.filter((s) => s.expected_unbiased)
  const coverages = unbiased.map((s) => s.mean_coverage_95).filter(isFiniteNumber)
  const recovered = unbiased.filter((s) => s.passed).length
  return (
    <>
      {passed} of {result.checks.length} checks passed.
      {unbiased.length > 0 && (
        <>
          {' '}
          Over {formatInt(result.config.n_markets)} simulated markets per scenario, the models that should be unbiased are
          in {recovered} of {unbiased.length} cases
          {coverages.length > 0 && (
            <>
              , with 95% coverage from {formatPct(Math.min(...coverages), 0)} to {formatPct(Math.max(...coverages), 0)}
            </>
          )}
          ; the naive ones miss in the direction theory predicts.
        </>
      )}
    </>
  )
}

function ValidationContent({ result }: { result: ValidationResult }) {
  return (
    <>
      <Section title="Checks" description="Pass criteria: models expected to be unbiased keep the mean |relative bias| small and their 95% coverage between 90% and 98%; models built to fail are visibly biased.">
        <ul className="grid grid-cols-1 gap-x-10 gap-y-4 lg:grid-cols-2">
          {result.checks.map((check) => (
            <li key={check.name} className="flex items-start gap-3">
              {check.passed ? (
                <CircleCheck className="mt-0.5 size-5 shrink-0 text-good-ink" aria-hidden />
              ) : (
                <CircleX className="mt-0.5 size-5 shrink-0 text-critical-ink" aria-hidden />
              )}
              <div className="flex flex-col gap-0.5">
                <span className="text-[14px] font-semibold text-ink">
                  {check.name} <span className="sr-only">{check.passed ? 'passed' : 'failed'}</span>
                </span>
                <span className="text-[13px] text-ink-2">{check.detail}</span>
              </div>
              <Badge variant={check.passed ? 'good' : 'critical'} className="ml-auto">
                {check.passed ? 'Pass' : 'Fail'}
              </Badge>
            </li>
          ))}
        </ul>
      </Section>

      <SingleRunSection rows={result.single_run} />
      <MonteCarloSection result={result} />

      {result.explanation.length > 0 && (
        <Section title="Why the naive models fail">
          <div className="flex max-w-[74ch] flex-col gap-3.5 text-[15px] leading-[1.65] text-ink-2">
            {result.explanation.map((paragraph) => (
              <p key={paragraph}>{paragraph}</p>
            ))}
          </div>
        </Section>
      )}
      {result.notices.length > 0 && (
        <div className="border-t border-rule px-8 py-5">
          <NoticeList notices={result.notices} />
        </div>
      )}
    </>
  )
}

type TruthGroup = 'own_price' | 'cross_price' | 'event' | 'stock' | 'other'

/** Parameters are compared one kind at a time: each kind has its own scale and reference line. */
const TRUTH_GROUPS: Record<TruthGroup, { label: string; prefix?: string; reference: { value: number; label: string }; axis: string }> = {
  own_price: {
    label: 'Price elasticities',
    prefix: 'Own-price elasticity: ',
    reference: { value: -1, label: 'unit elastic (-1)' },
    axis: 'Own-price elasticity ε',
  },
  cross_price: {
    label: 'Competitor price',
    prefix: 'Competitor price effect: ',
    reference: { value: 0, label: 'no effect' },
    axis: 'Cross-elasticity κ',
  },
  event: { label: 'Events', reference: { value: 0, label: 'no effect' }, axis: 'Event effect (log scale)' },
  stock: { label: 'Stock', reference: { value: 0, label: 'no effect' }, axis: 'Stock effect (log scale)' },
  other: { label: 'Other', reference: { value: 0, label: 'zero' }, axis: 'Estimate' },
}

function truthGroup(row: TruthComparison): TruthGroup {
  if (row.group === 'own_price' || row.group === 'cross_price' || row.group === 'event') return row.group
  if (row.group === 'competitor_stockout' || row.group === 'own_stock') return 'stock'
  return 'other'
}

function SingleRunSection({ rows }: { rows: TruthComparison[] }) {
  const groups = (Object.keys(TRUTH_GROUPS) as TruthGroup[]).filter((g) => rows.some((r) => truthGroup(r) === g))
  const [group, setGroup] = useState<TruthGroup>(groups[0] ?? 'own_price')
  const shown = rows.filter((r) => truthGroup(r) === group)
  const spec = TRUTH_GROUPS[group]

  const models = MODEL_IDS.filter((id) => rows.some((r) => r.estimates.some((e) => e.model_id === id)))
  const points: ForestPoint[] = shown.flatMap((r) =>
    r.estimates.map((e) => ({ row: r.parameter, series: e.model_id, estimate: e.estimate, lo: e.ci_low, hi: e.ci_high })),
  )
  const truths = new Map(shown.map((r) => [r.parameter, r.true_value]))
  const series = models.map((id) => ({ key: id, label: `${id} ${MODEL_SHORT_NAMES[id]}`, color: MODEL_COLORS[id] }))
  const flat = rows.flatMap((r) => r.estimates.map((e) => ({ r, e })))
  const covered = flat.filter(({ e }) => e.covered).length

  return (
    <Section
      title="This market: truth against each model"
      description={`Diamonds are the true values; a diamond inside a whisker means that 95% interval covered the truth (${covered} of ${flat.length} here, over all parameters). One market is one draw, so a single miss proves little: the Monte Carlo below is the real test.`}
    >
      <Figure
        label="True values and estimates on this dataset"
        legend={
          <Legend
            items={[
              ...series.map((s) => ({ label: s.label, color: s.color, key: 'whisker' as const })),
              { label: 'True value', color: REFERENCE_INK, key: 'diamond' as const },
            ]}
          />
        }
        controls={
          groups.length > 1 ? (
            <ToggleGroup type="single" value={group} onValueChange={(v) => v && setGroup(v as TruthGroup)} aria-label="Parameters shown">
              {groups.map((g) => (
                <ToggleGroupItem key={g} value={g}>
                  {TRUTH_GROUPS[g].label}
                  <span className="tabular text-muted-ink">{rows.filter((r) => truthGroup(r) === g).length}</span>
                </ToggleGroupItem>
              ))}
            </ToggleGroup>
          ) : undefined
        }
        table={{
          columns: [
            { header: 'Parameter', cell: ({ r }) => r.label },
            { header: 'Truth', numeric: true, cell: ({ r }) => formatNumber(r.true_value, 2) },
            { header: 'Model', cell: ({ e }) => e.model_id },
            { header: 'Estimate (95% interval)', numeric: true, cell: ({ e }) => formatInterval(e.estimate, e.ci_low, e.ci_high, 2) },
            {
              header: 'Covers the truth',
              cell: ({ e }) => (e.covered === null ? 'n/a' : e.covered ? 'yes' : 'no'),
            },
          ],
          rows: flat,
          rowKey: ({ r, e }) => `${r.parameter}-${e.model_id}`,
        }}
      >
        <ForestPlot
          rows={shown.map((r) => ({ key: r.parameter, label: spec.prefix ? r.label.replace(spec.prefix, '') : r.label }))}
          series={series}
          points={points}
          truths={truths}
          reference={spec.reference}
          format={(v) => formatNumber(v, 2)}
          tickFormat={numberTickFormatter}
          axisLabel={spec.axis}
          labelWidth={group === 'stock' ? 220 : 180}
        />
      </Figure>
    </Section>
  )
}

function Verdict({ summary }: { summary: MonteCarloSummary }) {
  if (summary.passed === null) {
    return (
      <span className="flex items-center gap-1.5 text-muted-ink">
        <MinusCircle className="size-4" aria-hidden /> Not judged
      </span>
    )
  }
  const text = summary.expected_unbiased
    ? summary.passed
      ? 'Unbiased, as theory says'
      : 'Should be unbiased, is not'
    : summary.passed
      ? 'Biased, as theory says'
      : 'Should be biased, is not'
  return (
    <span className={cn('flex items-center gap-1.5', summary.passed ? 'text-good-ink' : 'text-critical-ink')}>
      {summary.passed ? <CircleCheck className="size-4" aria-hidden /> : <CircleX className="size-4" aria-hidden />}
      <span className="font-medium">{summary.passed ? 'Pass' : 'Fail'}</span>
      <span className="text-ink-2">{text}</span>
    </span>
  )
}

/** Coverage on 0..100% with the 90-98% pass band shaded and the nominal 95% dashed. */
function CoverageGlyph({ value, color }: { value: number | null; color: string }) {
  const width = 150
  const pad = 5
  const x = (v: number) => pad + Math.min(1, Math.max(0, v)) * (width - 2 * pad)
  return (
    <svg width={width} height={16} role="img" aria-label={value === null ? 'no coverage' : `coverage ${formatPct(value, 0)}`}>
      <rect x={x(0.9)} y={2} width={x(0.98) - x(0.9)} height={12} rx={2} fill="var(--chart-band)" fillOpacity={0.18} />
      <line x1={pad} x2={width - pad} y1={8} y2={8} stroke="var(--chart-grid)" strokeWidth={2} />
      <line x1={x(0.95)} x2={x(0.95)} y1={1} y2={15} stroke="var(--muted-ink)" strokeDasharray="2 2" />
      {isFiniteNumber(value) && <circle cx={x(value)} cy={8} r={4.5} fill={color} stroke="var(--surface)" strokeWidth={2} />}
    </svg>
  )
}

function MonteCarloSection({ result }: { result: ValidationResult }) {
  const columns: Column<MonteCarloSummary>[] = [
    {
      header: 'Model',
      cell: (s) => (
        <span className="flex items-center gap-2">
          <span className="size-2.5 shrink-0 rounded-full" style={{ background: MODEL_COLORS[s.model_id] }} aria-hidden />
          <span className="font-medium">{s.model_id}</span>
          {MODEL_SHORT_NAMES[s.model_id]}
        </span>
      ),
    },
    {
      header: 'Theory says',
      cell: (s) => <span className="text-ink-2">{s.expected_unbiased ? 'unbiased' : 'biased'}</span>,
    },
    { header: 'Mean |relative bias|', numeric: true, cell: (s) => formatPct(s.mean_abs_relative_bias, 0) },
    {
      header: '95% coverage (band: 90-98%)',
      cell: (s) => (
        <span className="flex items-center gap-2">
          <CoverageGlyph value={s.mean_coverage_95} color={MODEL_COLORS[s.model_id]} />
          <span className="tabular w-10 text-right">{formatPct(s.mean_coverage_95, 0)}</span>
        </span>
      ),
    },
    {
      header: 'Runs',
      numeric: true,
      cell: (s) => (
        <span>
          {formatInt(s.n_runs)}
          {s.n_failed > 0 && <span className="text-critical-ink"> ({s.n_failed} failed)</span>}
        </span>
      ),
    },
    { header: 'Verdict', cell: (s) => <Verdict summary={s} /> },
  ]

  const detailColumns: Column<MonteCarloRow>[] = [
    { header: 'Scenario', cell: (r) => SCENARIO_LABELS[r.scenario] },
    { header: 'Model', cell: (r) => r.model_id },
    { header: 'Parameter', cell: (r) => r.label },
    { header: 'Truth', numeric: true, cell: (r) => formatNumber(r.true_value, 2) },
    { header: 'Mean estimate', numeric: true, cell: (r) => formatNumber(r.mean_estimate, 3) },
    { header: 'Bias', numeric: true, cell: (r) => formatSigned(r.bias, 3) },
    { header: 'Relative bias', numeric: true, cell: (r) => (r.relative_bias === null ? '—' : formatPct(r.relative_bias, 1)) },
    { header: 'RMSE', numeric: true, cell: (r) => formatNumber(r.rmse, 3) },
    { header: 'Coverage', numeric: true, cell: (r) => formatPct(r.coverage_95, 0) },
    { header: 'Runs', numeric: true, cell: (r) => formatInt(r.n_runs) },
  ]

  return (
    <Section
      title="Monte Carlo: many markets, known truth"
      description="Each scenario re-simulates many markets with one trap switched on and refits every model. Bias and coverage are averaged over the per-category elasticities."
    >
      <div className="flex flex-col gap-10">
        {result.scenarios.map((scenario) => {
          const rows = result.summary.filter((s) => s.scenario === scenario.key)
          if (rows.length === 0) return null
          return (
            <div key={scenario.key} className="flex flex-col gap-3">
              <div className="flex flex-wrap items-baseline gap-x-3 gap-y-1">
                <h3 className="text-[14px] font-semibold text-ink">{scenario.label}</h3>
                <span className="text-[13px] text-muted-ink">{scenario.description}</span>
                <span className="flex flex-wrap gap-1.5">
                  {Object.entries(scenario.settings).map(([key, value]) => (
                    <Badge key={key} variant="outline" className="font-normal">
                      {key.replaceAll('_', ' ')} = {String(value)}
                    </Badge>
                  ))}
                </span>
              </div>
              <DataTable columns={columns} rows={rows} rowKey={(s) => `${s.scenario}-${s.model_id}`} caption={`Monte Carlo summary: ${scenario.label}`} />
            </div>
          )
        })}
        <details className="group">
          <summary className="cursor-pointer text-[13px] font-medium text-signal select-none hover:underline">
            Every parameter in every scenario ({formatInt(result.monte_carlo.length)} rows)
          </summary>
          <div className="mt-4">
            <DataTable
              columns={detailColumns}
              rows={result.monte_carlo}
              rowKey={(r) => `${r.scenario}-${r.model_id}-${r.parameter}`}
              maxHeight={460}
              caption="Monte Carlo results per parameter"
            />
          </div>
        </details>
      </div>
    </Section>
  )
}

