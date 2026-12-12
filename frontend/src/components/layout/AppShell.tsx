/**
 * The frame around every page: navigation on the left, a top bar with the dataset switcher,
 * the simulated-data badge, background jobs and backend status, then the page itself.
 */
import { Suspense } from 'react'
import { Outlet, useMatch } from 'react-router'

import { useDataset, useHealth } from '@/api/queries'
import { SimulatedBadge } from '@/components/common/SimulatedBadge'
import { PageSkeleton } from '@/components/common/States'
import { lastDatasetId } from '@/lib/dataset-context'
import { cn } from '@/lib/utils'

import { DatasetSwitcher } from './DatasetSwitcher'
import { JobsMenu } from './JobsMenu'
import { Sidebar } from './Sidebar'

function BackendStatus() {
  const health = useHealth()
  const ok = health.data?.status === 'ok'
  const label = health.isPending ? 'Connecting' : ok ? 'Backend online' : 'Backend offline'
  return (
    <span className="flex items-center gap-1.5 text-xs text-muted-ink" title={health.data ? `Version ${health.data.version}` : undefined}>
      <span
        className={cn('size-1.5 rounded-full', health.isPending ? 'bg-faint-ink' : ok ? 'bg-good' : 'bg-critical')}
        aria-hidden
      />
      {label}
    </span>
  )
}

export function AppShell() {
  const match = useMatch('/d/:datasetId/*')
  const routeDatasetId = match?.params.datasetId ?? null
  const datasetId = routeDatasetId ?? lastDatasetId()
  const dataset = useDataset(datasetId ?? undefined)
  const current = dataset.data

  return (
    <div className="flex min-h-screen bg-paper">
      <a
        href="#main"
        className="sr-only focus:not-sr-only focus:fixed focus:top-2 focus:left-2 focus:z-50 focus:rounded focus:bg-surface focus:px-3 focus:py-2"
      >
        Skip to content
      </a>
      <Sidebar datasetId={dataset.isError ? null : datasetId} dataset={current} />
      <div className="flex min-w-0 flex-1 flex-col">
        <header className="flex h-14 shrink-0 items-center justify-between gap-4 pr-6 pl-3">
          <div className="flex min-w-0 items-center gap-3">
            <DatasetSwitcher current={dataset.isError ? undefined : current} open={routeDatasetId !== null} />
            {routeDatasetId && current?.source === 'simulated' && <SimulatedBadge compact />}
          </div>
          <div className="flex items-center gap-4">
            <JobsMenu />
            <BackendStatus />
          </div>
        </header>
        <main id="main" className="min-w-0 flex-1 pr-6 pb-8 pl-1">
          <Suspense fallback={<PageSkeleton />}>
            <Outlet />
          </Suspense>
        </main>
      </div>
    </div>
  )
}
