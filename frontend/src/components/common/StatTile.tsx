import type * as React from 'react'

import { cn } from '@/lib/utils'

/**
 * A headline number: sentence-case label, the value (proportional figures), an optional line of
 * context underneath (an interval, a comparison). Tiles sit in a row divided by hairlines.
 */
export function StatTile({
  label,
  value,
  detail,
  className,
}: {
  label: string
  value: React.ReactNode
  detail?: React.ReactNode
  className?: string
}) {
  return (
    <div className={cn('flex min-w-0 flex-col gap-1 py-1', className)}>
      <span className="text-[12.5px] text-muted-ink">{label}</span>
      <span className="text-[22px] leading-tight font-semibold tracking-[-0.01em] text-ink">{value}</span>
      {detail && <span className="text-xs text-muted-ink">{detail}</span>}
    </div>
  )
}

export function StatRow({ children, className }: { children: React.ReactNode; className?: string }) {
  return (
    <div
      className={cn(
        'grid grid-cols-2 gap-x-6 gap-y-4 sm:grid-cols-3 lg:grid-flow-col lg:auto-cols-fr lg:grid-cols-none lg:divide-x lg:divide-rule [&>*]:lg:pl-6 [&>*:first-child]:lg:pl-0',
        className,
      )}
    >
      {children}
    </div>
  )
}
