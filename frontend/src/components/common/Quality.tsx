/**
 * The data-quality report, shared by Overview and the upload flow: issues by severity (icon and
 * label, never colour alone), what is switched off because an input is missing, and which
 * optional inputs the data has.
 */
import { CircleAlert, CircleCheck, Info, TriangleAlert } from 'lucide-react'

import type { ValidationIssue, ValidationReport } from '@/api/schema.gen'
import { Badge } from '@/components/ui/badge'
import { formatInt } from '@/lib/format'
import { cn } from '@/lib/utils'

const SEVERITY = {
  error: { icon: CircleAlert, label: 'Error', className: 'text-critical-ink' },
  warning: { icon: TriangleAlert, label: 'Warning', className: 'text-warning-ink' },
  info: { icon: Info, label: 'Note', className: 'text-signal' },
} as const

export function IssueList({ issues }: { issues: readonly ValidationIssue[] }) {
  const order = { error: 0, warning: 1, info: 2 }
  const sorted = [...issues].sort((a, b) => order[a.severity] - order[b.severity])
  return (
    <ul className="flex flex-col divide-y divide-rule-soft">
      {sorted.map((issue) => {
        const style = SEVERITY[issue.severity]
        const Icon = style.icon
        return (
          <li key={`${issue.table}-${issue.code}-${issue.column}`} className="flex items-start gap-3 py-2.5 first:pt-0">
            <Icon className={cn('mt-0.5 size-4 shrink-0', style.className)} aria-hidden />
            <div className="flex min-w-0 flex-col gap-0.5">
              <p className="text-[13.5px] text-ink">
                <span className="sr-only">{style.label}: </span>
                {issue.message}
              </p>
              <p className="text-xs text-muted-ink">
                {issue.table}
                {issue.column ? `.${issue.column}` : ''}, {formatInt(issue.count)} affected
                {issue.examples.length > 0 && <>, e.g. {issue.examples.slice(0, 3).join('; ')}</>}
              </p>
            </div>
          </li>
        )
      })}
    </ul>
  )
}

const CAPABILITY_LABELS: Record<keyof ValidationReport['capabilities'], string> = {
  has_competitors: 'Competitor prices',
  has_stock: 'Stock levels',
  has_cost: 'Unit costs',
  has_truth: 'Known true values',
  has_events: 'Calendar events',
}

export function CapabilityList({ capabilities }: { capabilities: ValidationReport['capabilities'] }) {
  return (
    <ul className="flex flex-wrap gap-2">
      {(Object.keys(CAPABILITY_LABELS) as (keyof typeof CAPABILITY_LABELS)[]).map((key) => (
        <li key={key}>
          <Badge variant={capabilities[key] ? 'outline' : 'secondary'} className={capabilities[key] ? '' : 'text-muted-ink line-through decoration-faint-ink'}>
            {capabilities[key] ? <CircleCheck className="text-good-ink" aria-hidden /> : null}
            {CAPABILITY_LABELS[key]}
            <span className="sr-only">{capabilities[key] ? ' available' : ' missing'}</span>
          </Badge>
        </li>
      ))}
    </ul>
  )
}


/** Plain sentences on what is switched off, e.g. "No competitor data: competitor terms are dropped." */
export function DegradedList({ sentences }: { sentences: readonly string[] }) {
  if (sentences.length === 0) return null
  return (
    <div className="mt-3 flex flex-col gap-2">
      <h3 className="text-[13px] font-semibold text-ink">Switched off</h3>
      <ul className="flex flex-col gap-1.5">
        {sentences.map((sentence) => (
          <li key={sentence} className="flex gap-2 text-[13px] text-ink-2">
            <TriangleAlert className="mt-0.5 size-4 shrink-0 text-warning-ink" aria-hidden />
            {sentence}
          </li>
        ))}
      </ul>
    </div>
  )
}
