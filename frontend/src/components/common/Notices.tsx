import { CircleAlert, Info, TriangleAlert } from 'lucide-react'

import type { Notice } from '@/api/schema.gen'
import { Badge } from '@/components/ui/badge'
import { bySeverity, noticeInfo, type NoticeTone } from '@/lib/notices'
import { cn } from '@/lib/utils'

const LEVEL_STYLE: Record<NoticeTone, { icon: typeof Info; className: string; label: string }> = {
  info: { icon: Info, className: 'text-signal', label: 'Note' },
  warning: { icon: TriangleAlert, className: 'text-warning-ink', label: 'Warning' },
  error: { icon: CircleAlert, className: 'text-critical-ink', label: 'Error' },
}

/**
 * Messages about a result: something dropped, degraded or suspicious. Icon + text, never colour
 * alone; errors first, then warnings, then notes.
 */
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
  const shown = bySeverity(notices.filter((notice) => !hideCodes.includes(notice.code)))
  if (shown.length === 0) return null
  return (
    <ul className={cn('flex flex-col gap-1.5', className)}>
      {shown.map((notice) => {
        const style = LEVEL_STYLE[notice.level]
        const Icon = style.icon
        return (
          <li key={`${notice.code}-${notice.message}`} className="flex items-start gap-2 text-[13px] leading-relaxed text-ink-2">
            <Icon className={cn('mt-[3px] size-4 shrink-0', style.className)} aria-label={style.label} />
            <span>{notice.message}</span>
          </li>
        )
      })}
    </ul>
  )
}

const CHIP_VARIANT: Record<NoticeTone, 'secondary' | 'warning' | 'critical'> = {
  info: 'secondary',
  warning: 'warning',
  error: 'critical',
}

const MARK_STYLE: Record<NoticeTone, string> = {
  info: 'bg-secondary text-ink-2',
  warning: 'bg-warning/18 text-warning-ink',
  error: 'bg-critical/10 text-critical-ink',
}

/**
 * Codes as small icons, the label as hover title and screen-reader text: for codes a table already
 * names once above its rows, so each row only needs a reminder.
 */
export function NoticeMarks({ codes }: { codes: readonly string[] }) {
  const marks = bySeverity(codes.map((code) => ({ code, ...noticeInfo(code), level: noticeInfo(code).tone })))
  return (
    <span className="inline-flex items-center gap-1">
      {marks.map((mark) => {
        const Icon = LEVEL_STYLE[mark.level].icon
        return (
          <span
            key={mark.code}
            title={mark.label}
            className={cn('inline-flex size-5 items-center justify-center rounded', MARK_STYLE[mark.level])}
          >
            <Icon className="size-3" aria-hidden />
            <span className="sr-only">{mark.label}</span>
          </span>
        )
      })}
    </span>
  )
}

/** Warning codes as short chips (for table rows), most severe first. Unknown codes still show. */
export function NoticeChips({ codes }: { codes: readonly string[] }) {
  const chips = bySeverity(codes.map((code) => ({ code, ...noticeInfo(code), level: noticeInfo(code).tone })))
  return (
    <span className="flex flex-wrap gap-1">
      {chips.map((chip) => {
        const Icon = LEVEL_STYLE[chip.level].icon
        return (
          <Badge key={chip.code} variant={CHIP_VARIANT[chip.level]} title={chip.code}>
            <Icon aria-hidden />
            {chip.label}
          </Badge>
        )
      })}
    </span>
  )
}
