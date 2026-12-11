/**
 * HTML legend for charts. The key mirrors the mark: a short line for lines, a dot for points,
 * a filled square for bars and bands, a hollow diamond for true values, a dashed stroke for
 * reference lines. Text stays in ink; only the key carries colour.
 */
import { cn } from '@/lib/utils'

export type LegendKey = 'line' | 'dot' | 'rect' | 'band' | 'diamond' | 'dashed' | 'whisker'

export interface LegendItem {
  label: string
  color: string
  key: LegendKey
}

export function LegendSwatch({ color, kind }: { color: string; kind: LegendKey }) {
  return (
    <svg width={18} height={12} viewBox="0 0 18 12" aria-hidden className="shrink-0">
      {kind === 'line' && <line x1={1} x2={17} y1={6} y2={6} stroke={color} strokeWidth={2} strokeLinecap="round" />}
      {kind === 'dashed' && <line x1={1} x2={17} y1={6} y2={6} stroke={color} strokeWidth={1.5} strokeDasharray="4 3" />}
      {kind === 'dot' && <circle cx={9} cy={6} r={4} fill={color} />}
      {kind === 'rect' && <rect x={3} y={1} width={12} height={10} rx={2} fill={color} />}
      {kind === 'band' && <rect x={1} y={1} width={16} height={10} rx={2} fill={color} fillOpacity={0.16} />}
      {kind === 'diamond' && (
        <path d="M 9 1.5 L 13.5 6 L 9 10.5 L 4.5 6 Z" fill="var(--surface)" stroke={color} strokeWidth={1.25} />
      )}
      {kind === 'whisker' && (
        <g stroke={color} strokeWidth={1.5} strokeLinecap="round">
          <line x1={2} x2={16} y1={6} y2={6} />
          <line x1={2} x2={2} y1={2.5} y2={9.5} />
          <line x1={16} x2={16} y1={2.5} y2={9.5} />
          <circle cx={9} cy={6} r={3} fill={color} stroke="none" />
        </g>
      )}
    </svg>
  )
}

export function Legend({ items, className }: { items: readonly LegendItem[]; className?: string }) {
  if (items.length === 0) return null
  return (
    <ul className={cn('flex flex-wrap items-center gap-x-4 gap-y-1.5 text-xs text-ink-2', className)}>
      {items.map((item) => (
        <li key={item.label} className="flex items-center gap-1.5">
          <LegendSwatch color={item.color} kind={item.key} />
          {item.label}
        </li>
      ))}
    </ul>
  )
}
