/**
 * The frame shared by the four job-based analysis pages (Drivers, Accuracy, Competitor forecast,
 * Validation): header with the question and the one-sentence answer, the Run / Run again
 * control with optional settings, live job progress with Cancel, and the states in between:
 *
 *   loading            -> skeleton
 *   409 not ready      -> "not run yet" state with a Run button
 *   job running        -> progress bar (old results stay visible underneath)
 *   job failed         -> the server's error, with Run again
 *   ready              -> the page's sections
 */
import { Play, RefreshCw, Settings2 } from 'lucide-react'
import type * as React from 'react'

import { isApiError, type ApiError } from '@/api/client'
import type { AnalysisConfigMap, AnalysisRun } from '@/api/jobs'
import type { AnalysisKind, AnalysisResultMap } from '@/api/queries'
import type { DatasetSummary } from '@/api/schema.gen'
import { Button } from '@/components/ui/button'
import { Popover, PopoverContent, PopoverTrigger } from '@/components/ui/popover'
import { formatDateTime } from '@/lib/format'
import { ANALYSIS_LABELS } from '@/lib/vocabulary'

import { ExplainButton, type ExplainPage } from './ExplainSheet'
import { JobProgress } from './JobProgress'
import { PageHeader, PageSheet } from './Page'
import { EmptyState, ErrorState, InlineError, PageSkeleton } from './States'

interface QueryLike<T> {
  data: T | undefined
  error: ApiError | null
  isPending: boolean
  isFetching: boolean
  refetch: () => unknown
}

export interface AnalysisFrameProps<K extends AnalysisKind> {
  kind: K
  dataset: DatasetSummary
  query: QueryLike<AnalysisResultMap[K]>
  run: AnalysisRun<K>
  config: AnalysisConfigMap[K]
  /** Settings form for the run (shown in the empty state and behind "Settings"). */
  settings?: React.ReactNode
  question: string
  finding?: (result: AnalysisResultMap[K]) => React.ReactNode
  meta?: (result: AnalysisResultMap[K]) => React.ReactNode
  /** What running it does, for the empty state. */
  emptyText: React.ReactNode
  runLabel: string
  explainPage?: ExplainPage
  /** Whether a result has anything to explain (default: yes). */
  explainable?: (result: AnalysisResultMap[K]) => boolean
  /** Whether results here come from simulated data (shows the badge). */
  simulated: boolean
  children: (result: AnalysisResultMap[K]) => React.ReactNode
}

export function AnalysisFrame<K extends AnalysisKind>({
  kind,
  dataset,
  query,
  run,
  config,
  settings,
  question,
  finding,
  meta,
  emptyText,
  runLabel,
  explainPage,
  explainable = () => true,
  simulated,
  children,
}: AnalysisFrameProps<K>) {
  const result = query.data
  const notReady = isApiError(query.error, 'analysis_not_ready')
  const busy = run.isActive || run.isStarting
  const lastJob = run.job
  const failedJob = lastJob && (lastJob.state === 'failed' || lastJob.state === 'cancelled') ? lastJob : null
  const label = ANALYSIS_LABELS[kind]

  const runButton = (variant: 'default' | 'outline') => (
    <Button variant={variant} onClick={() => run.start(config)} disabled={busy}>
      {result ? <RefreshCw /> : <Play />}
      {result ? 'Run again' : runLabel}
    </Button>
  )

  const settingsButton = settings ? (
    <Popover>
      <PopoverTrigger asChild>
        <Button variant="ghost" size="icon" aria-label={`${label} settings`} disabled={busy}>
          <Settings2 />
        </Button>
      </PopoverTrigger>
      <PopoverContent align="end" className="w-[22rem]">
        <div className="flex flex-col gap-4">
          <p className="text-sm font-semibold">{label} settings</p>
          {settings}
        </div>
      </PopoverContent>
    </Popover>
  ) : null

  return (
    <PageSheet>
      <PageHeader
        question={question}
        simulated={simulated}
        finding={result && finding ? finding(result) : undefined}
        meta={result ? (meta?.(result) ?? `Last run ${formatDateTime(lastRunAt(dataset, kind))}`) : undefined}
        actions={
          result || run.isActive ? (
            <>
              {explainPage && result && explainable(result) && <ExplainButton datasetId={dataset.id} page={explainPage} />}
              {settingsButton}
              {runButton('outline')}
            </>
          ) : undefined
        }
      >
        {lastJob && (run.isActive || failedJob) && (
          <JobProgress
            job={lastJob}
            title={run.isActive ? `Running ${label.toLowerCase()}` : `${label} did not finish`}
            onCancel={run.cancel}
            isCancelling={run.isCancelling}
            afterNote={result ? 'The results below are from the last run that finished.' : undefined}
          />
        )}
        <InlineError error={run.startError} />
      </PageHeader>

      {query.isPending && !run.isActive && <PageSkeleton />}

      {notReady && !run.isActive && (
        <div className="border-t border-rule px-8">
          <EmptyState title={EMPTY_TITLES[kind]} action={runButton('default')}>
            {emptyText}
          </EmptyState>
          {settings && (
            <div className="mb-10 max-w-xl rounded-lg border border-rule p-5">
              <p className="mb-4 text-sm font-semibold text-ink">Settings</p>
              {settings}
            </div>
          )}
        </div>
      )}

      {query.error && !notReady && (
        <div className="border-t border-rule px-8 py-6">
          <ErrorState error={query.error} onRetry={() => void query.refetch()} />
        </div>
      )}

      {result && <div className={query.isFetching ? 'opacity-70 transition-opacity' : undefined}>{children(result)}</div>}
    </PageSheet>
  )
}

const EMPTY_TITLES: Record<AnalysisKind, string> = {
  drivers: 'The drivers have not been estimated for this dataset yet',
  accuracy: 'The backtest has not been run on this dataset yet',
  competitor_forecast: 'There is no competitor forecast for this dataset yet',
  validation: 'Validation has not been run on this dataset yet',
}

function lastRunAt(dataset: DatasetSummary, kind: AnalysisKind): string | null {
  return dataset.analyses.find((analysis) => analysis.kind === kind)?.updated_at ?? null
}
