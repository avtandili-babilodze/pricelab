import { CircleAlert, Info, TriangleAlert } from 'lucide-react'

import type { Notice } from '@/api/schema.gen'
import { cn } from '@/lib/utils'

const LEVEL_STYLE: Record<Notice['level'], { icon: typeof Info; className: string; label: string }> = {
  info: { icon: Info, className: 'text-signal', label: 'Note' },
  warning: { icon: TriangleAlert, className: 'text-warning-ink', label: 'Warning' },
  error: { icon: CircleAlert, className: 'text-critical-ink', label: 'Error' },
}

/** Messages about a result: something dropped, degraded or suspicious. Icon + text, never colour alone. */
export function NoticeList({
  notices,
  className,
  hideCodes = [],
}: {
  notices: readonly Notice[]
  className?: string
  /** Codes already said elsewhere on the page (e.g. the simulated-data badge). */
  hideCodes?: readonly string[]
}) {
  const shown = notices.filter((notice) => !hideCodes.includes(notice.code))
  if (shown.length === 0) return null
  return (
    <ul className={cn('flex flex-col gap-1.5', className)}>
      {shown.map((notice) => {
        const style = LEVEL_STYLE[notice.level]
        const Icon = style.icon
        return (
          <li key={`${notice.code}-${notice.message}`} className="flex items-start gap-2 text-[13px] text-ink-2">
            <Icon className={cn('mt-0.5 size-4 shrink-0', style.className)} aria-label={style.label} />
            <span>{notice.message}</span>
          </li>
        )
      })}
    </ul>
  )
}
