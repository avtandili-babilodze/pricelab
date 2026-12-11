/**
 * Loading, empty and error states. An empty screen is an invitation to act; an error says what
 * happened and what to do, in the interface's voice.
 */
import { CircleAlert, RefreshCw } from 'lucide-react'
import type * as React from 'react'

import { describeError } from '@/lib/errors'
import { Button } from '@/components/ui/button'
import { Skeleton } from '@/components/ui/skeleton'
import { cn } from '@/lib/utils'

export function EmptyState({
  icon,
  title,
  children,
  action,
  className,
}: {
  icon?: React.ReactNode
  title: string
  children?: React.ReactNode
  action?: React.ReactNode
  className?: string
}) {
  return (
    <div className={cn('flex flex-col items-start gap-3 py-10', className)}>
      {icon && <div className="text-muted-ink [&_svg]:size-6">{icon}</div>}
      <div className="flex max-w-[62ch] flex-col gap-1.5">
        <h2 className="text-lg font-semibold text-ink">{title}</h2>
        {children && <div className="text-sm leading-relaxed text-muted-ink">{children}</div>}
      </div>
      {action && <div className="mt-1 flex flex-wrap items-center gap-3">{action}</div>}
    </div>
  )
}

export function ErrorState({
  error,
  onRetry,
  className,
}: {
  error: unknown
  onRetry?: () => void
  className?: string
}) {
  const { title, detail } = describeError(error)
  return (
    <div role="alert" className={cn('flex items-start gap-3 rounded-lg border border-critical/30 bg-critical/5 p-4', className)}>
      <CircleAlert className="mt-0.5 size-4 shrink-0 text-critical-ink" aria-hidden />
      <div className="flex min-w-0 flex-1 flex-col gap-1">
        <p className="text-sm font-semibold text-ink">{title}</p>
        <p className="text-[13px] text-ink-2">{detail}</p>
      </div>
      {onRetry && (
        <Button variant="outline" size="sm" onClick={onRetry}>
          <RefreshCw /> Try again
        </Button>
      )}
    </div>
  )
}

/** Inline error under a form control or action. */
export function InlineError({ error }: { error: unknown }) {
  if (!error) return null
  const { detail } = describeError(error)
  return (
    <p role="alert" className="flex items-start gap-1.5 text-[13px] text-critical-ink">
      <CircleAlert className="mt-0.5 size-3.5 shrink-0" aria-hidden />
      {detail}
    </p>
  )
}

/** A page-shaped skeleton: header lines, a tile row and a chart block. */
export function PageSkeleton() {
  return (
    <div className="flex flex-col gap-8 px-8 py-8" aria-busy="true" aria-label="Loading">
      <div className="flex flex-col gap-3">
        <Skeleton className="h-8 w-80" />
        <Skeleton className="h-4 w-[34rem] max-w-full" />
      </div>
      <div className="grid grid-cols-4 gap-6">
        {[0, 1, 2, 3].map((i) => (
          <div key={i} className="flex flex-col gap-2">
            <Skeleton className="h-3 w-24" />
            <Skeleton className="h-6 w-28" />
          </div>
        ))}
      </div>
      <Skeleton className="h-72 w-full" />
    </div>
  )
}

export function BlockSkeleton({ height = 240, className }: { height?: number; className?: string }) {
  return <Skeleton className={cn('w-full', className)} style={{ height }} />
}
