import { CircleAlert, CircleCheck, CircleSlash, LoaderCircle } from 'lucide-react'

import type { JobStatus } from '@/api/schema.gen'
import { Button } from '@/components/ui/button'
import { Progress } from '@/components/ui/progress'
import { formatPct } from '@/lib/format'
import { cn } from '@/lib/utils'

/**
 * A running (or finished) background job: what it is doing, how far it got, and a Cancel button.
 * Failed and cancelled jobs say so plainly, with the server's error message.
 */
export function JobProgress({
  job,
  title,
  onCancel,
  isCancelling = false,
  afterNote,
  className,
}: {
  job: JobStatus
  title: string
  onCancel?: () => void
  isCancelling?: boolean
  /** Said once the job has stopped, e.g. that older results are still shown. */
  afterNote?: string
  className?: string
}) {
  const active = job.state === 'queued' || job.state === 'running'
  const percent = Math.round(job.progress * 100)

  return (
    <div
      className={cn('flex flex-col gap-3 rounded-lg border border-rule bg-paper/60 p-4', className)}
      aria-live="polite"
    >
      <div className="flex items-center justify-between gap-4">
        <div className="flex min-w-0 items-center gap-2.5">
          {active && <LoaderCircle className="size-4 shrink-0 animate-spin text-signal" aria-hidden />}
          {job.state === 'succeeded' && <CircleCheck className="size-4 shrink-0 text-good-ink" aria-hidden />}
          {job.state === 'failed' && <CircleAlert className="size-4 shrink-0 text-critical-ink" aria-hidden />}
          {job.state === 'cancelled' && <CircleSlash className="size-4 shrink-0 text-muted-ink" aria-hidden />}
          <div className="flex min-w-0 flex-col">
            <span className="text-sm font-semibold text-ink">{title}</span>
            <span className="truncate text-[13px] text-muted-ink" data-testid="job-message">
              {job.state === 'queued' && 'Waiting to start'}
              {job.state === 'running' && (job.message || 'Working')}
              {job.state === 'succeeded' && 'Finished'}
              {job.state === 'failed' && `Failed: ${job.error ?? job.message}`}
              {job.state === 'cancelled' && 'Cancelled'}
              {!active && afterNote && `. ${afterNote}`}
            </span>
          </div>
        </div>
        <div className="flex shrink-0 items-center gap-3">
          {active && <span className="tabular text-sm text-ink-2">{formatPct(job.progress, 0)}</span>}
          {active && onCancel && (
            <Button variant="outline" size="sm" onClick={onCancel} disabled={isCancelling}>
              {isCancelling ? 'Cancelling' : 'Cancel'}
            </Button>
          )}
        </div>
      </div>
      {active && <Progress value={percent} aria-label={`${title}: ${percent}% done`} />}
    </div>
  )
}
