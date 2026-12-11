import { formatInterval, formatRange, type ValueFormatter } from '@/lib/format'
import { cn } from '@/lib/utils'

/**
 * An estimate in text: the value strong, its interval quieter beside it.
 * "-2.18  -2.36 to -2.01" (the same numbers formatInterval prints in one string).
 */
export function EstimateText({
  value,
  lo,
  hi,
  format = 2,
  className,
  stacked = false,
}: {
  value: number | null | undefined
  lo?: number | null
  hi?: number | null
  format?: ValueFormatter | number
  className?: string
  stacked?: boolean
}) {
  const range = formatRange(lo, hi, format)
  const point = formatInterval(value, null, null, format)
  return (
    <span
      className={cn('tabular inline-flex gap-x-1.5', stacked ? 'flex-col items-end gap-0' : 'items-baseline', className)}
      title={formatInterval(value, lo, hi, format)}
    >
      <span className="font-medium text-ink">{point}</span>
      {range && <span className="text-xs text-muted-ink">{range}</span>}
    </span>
  )
}
