/**
 * Tooltip body for every chart: the value leads (strong), the series name follows (secondary),
 * each row keyed by a short stroke of the series colour.
 */
import type * as React from 'react'

export interface TooltipRow {
  label: string
  value: string
  color?: string
  muted?: boolean
}

export function TooltipCard({ title, rows, footer }: { title?: string; rows: TooltipRow[]; footer?: React.ReactNode }) {
  return (
    <div className="pointer-events-none min-w-[11rem] rounded-md border border-rule bg-surface px-3 py-2 text-xs shadow-[0_8px_24px_rgba(20,32,51,0.14)]">
      {title && <div className="mb-1.5 font-medium text-muted-ink">{title}</div>}
      <ul className="flex flex-col gap-1">
        {rows.map((row) => (
          <li key={row.label} className="flex items-center gap-2">
            {row.color ? (
              <span className="h-0.5 w-3 shrink-0 rounded-full" style={{ background: row.color }} aria-hidden />
            ) : (
              <span className="w-3 shrink-0" aria-hidden />
            )}
            <span className={row.muted ? 'tabular text-ink-2' : 'tabular font-semibold text-ink'}>{row.value}</span>
            <span className="text-muted-ink">{row.label}</span>
          </li>
        ))}
      </ul>
      {footer && <div className="mt-1.5 border-t border-rule-soft pt-1.5 text-muted-ink">{footer}</div>}
    </div>
  )
}
