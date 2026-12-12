/**
 * Left navigation, grouped by what the user is doing: get data, explore it, explain sales,
 * decide prices, check the method, share results. Dataset pages link into the current (or last
 * opened) dataset; each analysis shows whether it has run.
 */
import {
  BadgeCheck,
  ChartLine,
  CircleAlert,
  CircleSlash,
  Database,
  FileSpreadsheet,
  LoaderCircle,
  Sigma,
  SlidersHorizontal,
  Tag,
  Target,
  Telescope,
  type LucideIcon,
} from 'lucide-react'
import { NavLink } from 'react-router'

import type { AnalysisKind } from '@/api/queries'
import type { DatasetSummary } from '@/api/schema.gen'
import { datasetPath, type DatasetPage } from '@/lib/dataset-context'
import { cn } from '@/lib/utils'

import { Logo } from './Logo'

interface NavItem {
  page: DatasetPage
  label: string
  icon: LucideIcon
  /** The analysis this page shows or needs. */
  analysis?: AnalysisKind
  requiresTruth?: boolean
  /** The page needs competitor prices (it explains itself when they are missing). */
  requiresCompetitors?: boolean
}

const GROUPS: { title: string; items: NavItem[] }[] = [
  { title: 'Explore', items: [{ page: 'overview', label: 'Overview', icon: ChartLine }] },
  { title: 'Explain', items: [{ page: 'drivers', label: 'Drivers of sales', icon: Sigma, analysis: 'drivers' }] },
  {
    title: 'Decide',
    items: [
      { page: 'what-if', label: 'What-if', icon: SlidersHorizontal, analysis: 'drivers' },
      { page: 'best-price', label: 'Best price', icon: Tag, analysis: 'drivers' },
      {
        page: 'competitors',
        label: 'Competitor forecast',
        icon: Telescope,
        analysis: 'competitor_forecast',
        requiresCompetitors: true,
      },
    ],
  },
  {
    title: 'Check',
    items: [
      { page: 'accuracy', label: 'Accuracy', icon: Target, analysis: 'accuracy' },
      { page: 'validation', label: 'Validation', icon: BadgeCheck, analysis: 'validation', requiresTruth: true },
    ],
  },
  { title: 'Share', items: [{ page: 'export', label: 'Excel export', icon: FileSpreadsheet }] },
]

const linkClass = ({ isActive }: { isActive: boolean }) =>
  cn(
    'group relative flex h-8 items-center gap-2.5 rounded-md px-2.5 text-[13.5px] font-medium transition-colors',
    isActive
      ? 'bg-surface text-ink shadow-[0_0_0_1px_var(--rule)] before:absolute before:top-1.5 before:bottom-1.5 before:-left-3 before:w-[3px] before:rounded-r before:bg-signal'
      : 'text-ink-2 hover:bg-ink/[0.04] hover:text-ink',
  )

function AnalysisMarker({ dataset, kind }: { dataset: DatasetSummary | undefined; kind: AnalysisKind }) {
  const state = dataset?.analyses.find((a) => a.kind === kind)
  if (!state || state.status === 'ready') return null
  if (state.status === 'running') {
    return <LoaderCircle className="ml-auto size-3.5 animate-spin text-signal" aria-label="Running" />
  }
  if (state.status === 'failed') {
    return <CircleAlert className="ml-auto size-3.5 text-critical-ink" aria-label="Last run failed" />
  }
  return (
    <span className="ml-auto flex items-center" title="Not run yet">
      <span className="size-2 rounded-full border border-faint-ink" aria-hidden />
      <span className="sr-only">(not run yet)</span>
    </span>
  )
}

export function Sidebar({ datasetId, dataset }: { datasetId: string | null; dataset: DatasetSummary | undefined }) {
  return (
    <nav aria-label="Main" className="sticky top-0 flex h-screen w-[232px] shrink-0 flex-col gap-6 overflow-y-auto px-4 pt-5 pb-6">
      <NavLink to="/data" className="px-1.5" aria-label="PriceLab home">
        <Logo />
      </NavLink>

      <div className="flex flex-col gap-1">
        <NavLink to="/data" className={linkClass} end={false}>
          <Database className="size-4 shrink-0" aria-hidden />
          Data sources
        </NavLink>
        {!datasetId && (
          <p className="mt-1 rounded-md border border-dashed border-rule px-2.5 py-2 text-[12px] leading-snug text-muted-ink">
            The pages below open once you simulate a market, load the sample or upload your data in{' '}
            <NavLink to="/data" className="font-medium text-signal underline-offset-2 hover:underline">
              Data sources
            </NavLink>
            .
          </p>
        )}
      </div>

      {GROUPS.map((group) => (
        <div key={group.title} className="flex flex-col gap-1">
          <span className="px-2.5 pb-1 text-xs font-medium text-faint-ink">{group.title}</span>
          {group.items.map((item) => {
            const Icon = item.icon
            const blocked = !datasetId || (item.requiresTruth && dataset && !dataset.capabilities.has_truth)
            if (blocked) {
              return (
                <span
                  key={item.page}
                  aria-disabled="true"
                  className="flex h-8 cursor-not-allowed items-center gap-2.5 rounded-md px-2.5 text-[13.5px] font-medium text-faint-ink"
                  title={datasetId ? 'Needs simulated data with known true values' : 'Choose a dataset first'}
                >
                  <Icon className="size-4 shrink-0" aria-hidden />
                  {item.label}
                  {datasetId && <span className="ml-auto text-[11px] font-normal">simulated only</span>}
                </span>
              )
            }
            return (
              <NavLink key={item.page} to={datasetPath(datasetId, item.page)} className={linkClass}>
                <Icon className="size-4 shrink-0" aria-hidden />
                <span className="truncate">{item.label}</span>
                {item.requiresCompetitors && dataset && !dataset.capabilities.has_competitors ? (
                  <span className="ml-auto flex items-center" title="This dataset has no competitor prices">
                    <CircleSlash className="size-3.5 text-faint-ink" aria-hidden />
                    <span className="sr-only">(no competitor data)</span>
                  </span>
                ) : (
                  item.analysis && <AnalysisMarker dataset={dataset} kind={item.analysis} />
                )}
              </NavLink>
            )
          })}
        </div>
      ))}

      <p className="mt-auto px-2.5 text-[11.5px] leading-relaxed text-faint-ink">
        Every estimate is shown with its 95% interval.
      </p>
    </nav>
  )
}
