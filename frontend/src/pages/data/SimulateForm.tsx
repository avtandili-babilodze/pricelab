/**
 * Simulator settings (SimulationConfig). The true parameters entered here are what the models
 * must later recover: that is the point of simulating. Defaults come from the server.
 */
import { Dices, Play, Plus, RotateCcw, Trash2 } from 'lucide-react'
import { useState, type ReactNode } from 'react'
import { useNavigate } from 'react-router'

import * as api from '@/api/endpoints'
import { useDatasetJob } from '@/api/jobs'
import { useSimulationDefaults } from '@/api/queries'
import type { SimulationConfigOutput } from '@/api/schema.gen'
import { JobProgress } from '@/components/common/JobProgress'
import { BlockSkeleton, ErrorState, InlineError } from '@/components/common/States'
import { Button } from '@/components/ui/button'
import { Input } from '@/components/ui/input'
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from '@/components/ui/select'
import { Slider } from '@/components/ui/slider'
import { ToggleGroup, ToggleGroupItem } from '@/components/ui/toggle-group'
import { datasetPath } from '@/lib/dataset-context'
import { formatNumber } from '@/lib/format'
import { newCategory, newCompetitor, validateSimulationForm, type SimulationForm } from '@/lib/simulation-form'
import { cn } from '@/lib/utils'

export function SimulateForm() {
  const defaults = useSimulationDefaults()
  if (defaults.isPending) return <BlockSkeleton height={520} />
  if (defaults.error) return <ErrorState error={defaults.error} onRetry={() => void defaults.refetch()} />
  return <SimulateFormBody defaults={defaults.data} />
}

function SimulateFormBody({ defaults }: { defaults: SimulationConfigOutput }) {
  const [form, setForm] = useState<SimulationForm>(() => structuredClone(defaults))
  const errors = validateSimulationForm(form)
  const valid = Object.keys(errors).length === 0
  const navigate = useNavigate()
  const job = useDatasetJob(
    () => api.simulateDataset(form),
    (datasetId) => navigate(datasetPath(datasetId, 'overview')),
  )
  const busy = job.isActive || job.isStarting

  const set = (patch: Partial<SimulationForm>) => setForm((f) => ({ ...f, ...patch }))
  const setCategory = (i: number, patch: Partial<SimulationForm['categories'][number]>) =>
    setForm((f) => ({ ...f, categories: f.categories.map((c, k) => (k === i ? { ...c, ...patch } : c)) }))
  const setCompetitor = (i: number, patch: Partial<SimulationForm['competitors'][number]>) =>
    setForm((f) => ({ ...f, competitors: f.competitors.map((c, k) => (k === i ? { ...c, ...patch } : c)) }))

  return (
    <form
      className="flex flex-col gap-10"
      onSubmit={(event) => {
        event.preventDefault()
        if (valid && !busy) job.start()
      }}
      aria-label="Simulator settings"
    >
      <FormGroup title="Market" description="The same settings and seed always produce the same market.">
        <div className="grid grid-cols-2 gap-x-6 gap-y-4 md:grid-cols-4">
          <FieldBox label="Seed" error={errors.seed}>
            <div className="flex gap-1.5">
              <NumberInput value={form.seed} onChange={(seed) => set({ seed })} label="Seed" invalid={Boolean(errors.seed)} />
              <Button
                type="button"
                variant="outline"
                size="icon"
                aria-label="Random seed"
                onClick={() => set({ seed: Math.floor(Math.random() * 100_000) })}
              >
                <Dices />
              </Button>
            </div>
          </FieldBox>
          <FieldBox label="First day" error={errors.start_date}>
            <Input type="date" value={form.start_date} onChange={(e) => set({ start_date: e.target.value })} aria-label="First day" />
          </FieldBox>
          <FieldBox label="Days of history" error={errors.n_days}>
            <NumberInput value={form.n_days} onChange={(n_days) => set({ n_days })} label="Days of history" step={1} invalid={Boolean(errors.n_days)} />
          </FieldBox>
          <FieldBox label="Products" error={errors.n_products}>
            <NumberInput value={form.n_products} onChange={(n_products) => set({ n_products })} label="Products" step={1} invalid={Boolean(errors.n_products)} />
          </FieldBox>
        </div>
      </FormGroup>

      <FormGroup
        title="Categories and their true demand"
        description="ε is the true own-price elasticity (below -1), κ the true effect of the cheapest competitor price. Prices are the typical list-price range in lari; weight sets each category's share of products."
        error={errors.categories}
      >
        <EditableTable
          headers={['Category', 'True ε', 'True κ', 'Lowest price', 'Highest price', 'Weight']}
          rows={form.categories.map((c, i) => {
            const e = (field: string) => errors[`categories.${i}.${field}`]
            return {
              key: String(i),
              cells: [
                <CellInput key="name" error={e('name')}>
                  <Input value={c.name} onChange={(ev) => setCategory(i, { name: ev.target.value })} aria-label={`Category ${i + 1} name`} aria-invalid={Boolean(e('name'))} />
                </CellInput>,
                <CellInput key="eps" error={e('elasticity')}>
                  <NumberInput value={c.elasticity} step={0.1} onChange={(v) => setCategory(i, { elasticity: v })} label={`${c.name} true elasticity`} invalid={Boolean(e('elasticity'))} />
                </CellInput>,
                <CellInput key="kappa" error={e('cross_elasticity')}>
                  <NumberInput value={c.cross_elasticity} step={0.1} onChange={(v) => setCategory(i, { cross_elasticity: v })} label={`${c.name} true cross effect`} invalid={Boolean(e('cross_elasticity'))} />
                </CellInput>,
                <CellInput key="lo" error={e('price_low')}>
                  <NumberInput value={c.price_low} step={10} onChange={(v) => setCategory(i, { price_low: v })} label={`${c.name} lowest price`} invalid={Boolean(e('price_low'))} />
                </CellInput>,
                <CellInput key="hi" error={e('price_high')}>
                  <NumberInput value={c.price_high} step={10} onChange={(v) => setCategory(i, { price_high: v })} label={`${c.name} highest price`} invalid={Boolean(e('price_high'))} />
                </CellInput>,
                <CellInput key="w" error={e('weight')}>
                  <NumberInput value={c.weight} step={0.1} onChange={(v) => setCategory(i, { weight: v })} label={`${c.name} weight`} invalid={Boolean(e('weight'))} />
                </CellInput>,
              ],
              onRemove: form.categories.length > 1 ? () => set({ categories: form.categories.filter((_, k) => k !== i) }) : undefined,
              removeLabel: `Remove ${c.name}`,
            }
          })}
        />
        <Button
          type="button"
          variant="outline"
          size="sm"
          className="self-start"
          disabled={form.categories.length >= 12}
          onClick={() => set({ categories: [...form.categories, newCategory(form.categories.length)] })}
        >
          <Plus /> Add category
        </Button>
      </FormGroup>

      <FormGroup
        title="Competitors"
        description="Leaders discount ahead of events; followers copy discounts a few days later. Price index is their typical price relative to ours. With no competitors the market runs in no-competitor mode."
        error={errors.competitors}
      >
        {form.competitors.length > 0 && (
          <EditableTable
            headers={['Competitor', 'Personality', 'Price index', 'Out of stock']}
            rows={form.competitors.map((c, i) => {
              const e = (field: string) => errors[`competitors.${i}.${field}`]
              return {
                key: String(i),
                cells: [
                  <CellInput key="name" error={e('name')}>
                    <Input value={c.name} onChange={(ev) => setCompetitor(i, { name: ev.target.value })} aria-label={`Competitor ${i + 1} name`} aria-invalid={Boolean(e('name'))} />
                  </CellInput>,
                  <Select key="p" value={c.personality} onValueChange={(v) => setCompetitor(i, { personality: v as 'leader' | 'follower' })}>
                    <SelectTrigger className="w-full" aria-label={`${c.name} personality`}>
                      <SelectValue />
                    </SelectTrigger>
                    <SelectContent>
                      <SelectItem value="leader">Leader</SelectItem>
                      <SelectItem value="follower">Follower</SelectItem>
                    </SelectContent>
                  </Select>,
                  <CellInput key="idx" error={e('price_index')}>
                    <NumberInput value={c.price_index} step={0.01} onChange={(v) => setCompetitor(i, { price_index: v })} label={`${c.name} price index`} invalid={Boolean(e('price_index'))} />
                  </CellInput>,
                  <CellInput key="so" error={e('stockout_rate')}>
                    <NumberInput value={c.stockout_rate} step={0.01} onChange={(v) => setCompetitor(i, { stockout_rate: v })} label={`${c.name} stockout rate`} invalid={Boolean(e('stockout_rate'))} />
                  </CellInput>,
                ],
                onRemove: () => set({ competitors: form.competitors.filter((_, k) => k !== i) }),
                removeLabel: `Remove ${c.name}`,
              }
            })}
          />
        )}
        <Button
          type="button"
          variant="outline"
          size="sm"
          className="self-start"
          disabled={form.competitors.length >= 8}
          onClick={() => set({ competitors: [...form.competitors, newCompetitor(form.competitors.length)] })}
        >
          <Plus /> Add competitor
        </Button>
      </FormGroup>

      <FormGroup
        title="How the market behaves"
        description="These switches build the traps the naive models fall into, and the instrument that gets M4 out of them."
      >
        <div className="grid grid-cols-1 gap-x-12 gap-y-6 md:grid-cols-2">
          <SliderField
            label="Holiday strength"
            help="Multiplies the default holiday and event lifts. Shops also discount before events, which fools a model without event terms."
            value={form.holiday_strength}
            min={0}
            max={3}
            step={0.1}
            display={`×${formatNumber(form.holiday_strength, 1)}`}
            onChange={(holiday_strength) => set({ holiday_strength })}
          />
          <div className="flex flex-col gap-2">
            <span className="text-[13px] font-medium text-ink-2">Our stockouts</span>
            <ToggleGroup
              type="single"
              value={form.stockout_level}
              onValueChange={(v) => v && set({ stockout_level: v as SimulationForm['stockout_level'] })}
              aria-label="How often our shop sells out"
            >
              {(['none', 'low', 'medium', 'high'] as const).map((level) => (
                <ToggleGroupItem key={level} value={level} className="capitalize">
                  {level}
                </ToggleGroupItem>
              ))}
            </ToggleGroup>
            <p className="text-xs leading-relaxed text-muted-ink">
              Sold-out days hide demand (censoring): sales stop at the stock level. M2 corrects for it.
            </p>
          </div>
          <SliderField
            label="Price endogeneity"
            help="How strongly our price reacts to unobserved demand shocks. Above 0, every plain regression is biased; 0 removes the trap."
            value={form.price_endogeneity}
            min={0}
            max={2}
            step={0.05}
            onChange={(price_endogeneity) => set({ price_endogeneity })}
          />
          <SliderField
            label="Supplier cost shocks (sd)"
            help="Cost changes move our price but not demand: the instrument M4 uses. 0 disables it."
            value={form.cost_shock_sd}
            min={0}
            max={0.3}
            step={0.01}
            onChange={(cost_shock_sd) => set({ cost_shock_sd })}
          />
          <SliderField
            label="Competitor stockout effect ρ"
            help="True lift when every competitor is out of stock (log scale)."
            value={form.competitor_stockout_effect}
            min={0}
            max={2}
            step={0.05}
            onChange={(competitor_stockout_effect) => set({ competitor_stockout_effect })}
          />
          <SliderField
            label="Demand shock persistence φ"
            help="AR(1) coefficient of the unobserved demand shock u: u(t) = φ·u(t-1) + noise."
            value={form.demand_shock_ar}
            min={0}
            max={0.95}
            step={0.05}
            onChange={(demand_shock_ar) => set({ demand_shock_ar })}
          />
          <SliderField
            label="Demand shock size (sd)"
            help="Standard deviation of the shock's innovations."
            value={form.demand_shock_sd}
            min={0}
            max={1}
            step={0.01}
            onChange={(demand_shock_sd) => set({ demand_shock_sd })}
          />
          <FieldBox
            label="Dispersion θ"
            error={errors.dispersion}
            help="Negative-binomial size: variance = λ + λ²/θ. Larger is closer to Poisson."
          >
            <NumberInput value={form.dispersion} step={0.5} onChange={(dispersion) => set({ dispersion })} label="Dispersion" invalid={Boolean(errors.dispersion)} />
          </FieldBox>
        </div>
      </FormGroup>

      <div className="flex flex-col gap-4 border-t border-rule pt-6">
        <div className="flex flex-wrap items-center gap-3">
          <Button type="submit" disabled={!valid || busy}>
            <Play /> Simulate market
          </Button>
          <Button type="button" variant="ghost" onClick={() => setForm(structuredClone(defaults))} disabled={busy}>
            <RotateCcw /> Reset to defaults
          </Button>
          {!valid && <span className="text-[13px] text-critical-ink">Fix the marked fields first.</span>}
        </div>
        <InlineError error={job.startError} />
        {job.job && <JobProgress job={job.job} title="Simulating the market" onCancel={job.cancel} isCancelling={job.isCancelling} />}
      </div>
    </form>
  )
}

// --- Small form building blocks ------------------------------------------------------------------

function FormGroup({
  title,
  description,
  error,
  children,
}: {
  title: string
  description?: string
  error?: string
  children: ReactNode
}) {
  return (
    <fieldset className="flex flex-col gap-4">
      <legend className="mb-1 flex flex-col gap-1">
        <span className="text-[14px] font-semibold text-ink">{title}</span>
        {description && <span className="max-w-[80ch] text-[13px] leading-relaxed text-muted-ink">{description}</span>}
      </legend>
      {error && <p className="text-[13px] text-critical-ink">{error}</p>}
      {children}
    </fieldset>
  )
}

function FieldBox({ label, error, help, children }: { label: string; error?: string; help?: string; children: ReactNode }) {
  return (
    <div className="flex flex-col gap-1.5">
      <span className="text-[13px] font-medium text-ink-2">{label}</span>
      {children}
      {error ? <span className="text-xs text-critical-ink">{error}</span> : help && <span className="text-xs leading-relaxed text-muted-ink">{help}</span>}
    </div>
  )
}

function CellInput({ error, children }: { error?: string; children: ReactNode }) {
  return (
    <div className="flex flex-col gap-1">
      {children}
      {error && <span className="text-[11.5px] text-critical-ink">{error}</span>}
    </div>
  )
}

function NumberInput({
  value,
  onChange,
  label,
  step = 'any',
  invalid,
}: {
  value: number
  onChange: (value: number) => void
  label: string
  step?: number | 'any'
  invalid?: boolean
}) {
  return (
    <Input
      type="number"
      inputMode="decimal"
      step={step}
      value={Number.isFinite(value) ? value : ''}
      onChange={(e) => onChange(e.target.value === '' ? Number.NaN : Number(e.target.value))}
      aria-label={label}
      aria-invalid={invalid || undefined}
    />
  )
}

function SliderField({
  label,
  help,
  value,
  min,
  max,
  step,
  display,
  onChange,
}: {
  label: string
  help: string
  value: number
  min: number
  max: number
  step: number
  display?: string
  onChange: (value: number) => void
}) {
  return (
    <div className="flex flex-col gap-2">
      <div className="flex items-baseline justify-between gap-3 text-[13px]">
        <span className="font-medium text-ink-2">{label}</span>
        <span className="tabular text-ink">{display ?? formatNumber(value, step < 0.1 ? 2 : 1)}</span>
      </div>
      <Slider value={[value]} min={min} max={max} step={step} onValueChange={([v = value]) => onChange(v)} aria-label={label} />
      <p className="text-xs leading-relaxed text-muted-ink">{help}</p>
    </div>
  )
}

function EditableTable({
  headers,
  rows,
}: {
  headers: string[]
  rows: { key: string; cells: ReactNode[]; onRemove?: () => void; removeLabel: string }[]
}) {
  return (
    <div className="overflow-x-auto">
      <table className="w-full max-w-5xl text-[13px]">
        <thead>
          <tr>
            {headers.map((h) => (
              <th key={h} className="pr-3 pb-2 text-left text-xs font-medium whitespace-nowrap text-muted-ink">
                {h}
              </th>
            ))}
            <th className="w-10" aria-label="Remove" />
          </tr>
        </thead>
        <tbody>
          {rows.map((row) => (
            <tr key={row.key} className="align-top">
              {row.cells.map((cell, i) => (
                <td key={i} className={cn('pr-3 pb-2', i === 0 ? 'min-w-40' : 'min-w-24')}>
                  {cell}
                </td>
              ))}
              <td className="pb-2">
                <Button type="button" variant="ghost" size="icon" onClick={row.onRemove} disabled={!row.onRemove} aria-label={row.removeLabel}>
                  <Trash2 />
                </Button>
              </td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  )
}
