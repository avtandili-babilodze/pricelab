import { FlaskConical } from 'lucide-react'

import { cn } from '@/lib/utils'

/**
 * The honesty label for simulated data: a hatched "specimen" chip. Shown wherever a number comes
 * from the simulator, so nobody mistakes it for a fact about a real market.
 */
export function SimulatedBadge({ className, compact = false }: { className?: string; compact?: boolean }) {
  return (
    <span
      className={cn(
        'bg-hatch inline-flex items-center gap-1.5 rounded border border-ink/25 bg-surface px-1.5 py-0.5 text-xs font-semibold text-ink',
        className,
      )}
      title="Simulated data: results prove the method, not facts about a real market."
    >
      <FlaskConical className="size-3.5" aria-hidden />
      {compact ? 'Simulated' : 'Simulated data'}
    </span>
  )
}
