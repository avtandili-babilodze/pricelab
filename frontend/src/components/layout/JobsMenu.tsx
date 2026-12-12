import { History, LoaderCircle } from 'lucide-react'
import { useState } from 'react'

import { useDatasets, useJobs } from '@/api/queries'
import type { JobStatus } from '@/api/schema.gen'
import { Button } from '@/components/ui/button'
import { Popover, PopoverContent, PopoverTrigger } from '@/components/ui/popover'
import { Progress } from '@/components/ui/progress'
import { formatDateTime, formatPct, formatSeconds } from '@/lib/format'

const KIND_LABELS: Record<JobStatus['kind'], string> = {
  simulate: 'Simulate market',
  load_sample: 'Load sample',
  drivers: 'Drivers',
  accuracy: 'Accuracy',
  competitor_forecast: 'Competitor forecast',
  validation: 'Validation',
}

const STATE_LABELS: Record<JobStatus['state'], string> = {
  queued: 'Queued',
  running: 'Running',
  succeeded: 'Done',
  failed: 'Failed',
  cancelled: 'Cancelled',
}

/** Background jobs of this server session, newest first; polls while any is running. */
export function JobsMenu() {
  const [open, setOpen] = useState(false)
  const jobs = useJobs(open)
  const datasets = useDatasets()
  const datasetNames = new Map((datasets.data ?? []).map((d) => [d.id, d.name]))
  const running = jobs.data?.filter((job) => job.state === 'queued' || job.state === 'running') ?? []

  return (
    <Popover
      open={open}
      onOpenChange={(next) => {
        setOpen(next)
        if (next) void jobs.refetch()
      }}
    >
      <PopoverTrigger asChild>
        <Button variant="ghost" size="sm" className="text-ink-2" aria-label="Background jobs">
          {running.length > 0 ? <LoaderCircle className="animate-spin text-signal" /> : <History />}
          Jobs
          {running.length > 0 && <span className="tabular text-signal">{running.length}</span>}
        </Button>
      </PopoverTrigger>
      <PopoverContent align="end" className="w-[22rem] p-0">
        <div className="border-b border-rule px-4 py-3 text-sm font-semibold">Background jobs</div>
        <ul className="max-h-80 overflow-y-auto">
          {jobs.data?.length === 0 && <li className="px-4 py-3 text-sm text-muted-ink">No jobs in this session.</li>}
          {jobs.data?.map((job) => (
            <li key={job.id} className="flex flex-col gap-1.5 border-b border-rule-soft px-4 py-2.5 last:border-0">
              <div className="flex items-baseline justify-between gap-3">
                <span className="text-[13px] font-medium text-ink">{KIND_LABELS[job.kind]}</span>
                <span className="text-xs text-muted-ink">{STATE_LABELS[job.state]}</span>
              </div>
              {(job.state === 'running' || job.state === 'queued') && (
                <div className="flex items-center gap-2">
                  <Progress value={job.progress * 100} className="flex-1" />
                  <span className="tabular text-xs text-ink-2">{formatPct(job.progress, 0)}</span>
                </div>
              )}
              <div className="flex justify-between gap-3 text-xs text-muted-ink">
                <span className={job.error ? 'truncate text-critical-ink' : 'truncate'} title={job.error ?? undefined}>
                  {jobDetail(job, job.dataset_id ? datasetNames.get(job.dataset_id) : undefined)}
                </span>
                <span className="shrink-0">{jobTiming(job)}</span>
              </div>
            </li>
          ))}
        </ul>
      </PopoverContent>
    </Popover>
  )
}

/** The second line of a job: its progress message while it runs, else its error or dataset. */
function jobDetail(job: JobStatus, datasetName: string | undefined): string {
  if (job.error) return job.error
  if (job.state === 'running' || job.state === 'queued') return job.message
  return datasetName ?? job.message
}

/** When it started, and how long it took once finished: "12 Dec 2026, 03:45 · 39 s". */
function jobTiming(job: JobStatus): string {
  const started = job.started_at ? Date.parse(job.started_at) : Number.NaN
  const finished = job.finished_at ? Date.parse(job.finished_at) : Number.NaN
  const took = Number.isFinite(started) && Number.isFinite(finished) ? ` · ${formatSeconds((finished - started) / 1000)}` : ''
  return `${formatDateTime(job.created_at)}${took}`
}
