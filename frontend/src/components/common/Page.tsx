/**
 * Page scaffolding. Every analysis page reads as: the question it answers (title), the answer in
 * one sentence (finding), then the evidence in sections separated by hairlines on one sheet.
 */
import type * as React from 'react'

import { cn } from '@/lib/utils'

import { SimulatedBadge } from './SimulatedBadge'

export function PageSheet({ children, className }: { children: React.ReactNode; className?: string }) {
  return (
    <div className={cn('rounded-xl border border-rule bg-surface shadow-[0_1px_0_rgba(20,32,51,0.03)]', className)}>
      {children}
    </div>
  )
}

export interface PageHeaderProps {
  /** The question the page answers, e.g. "What moves sales?" */
  question: string
  /** The answer in a sentence, computed from the result. */
  finding?: React.ReactNode
  /** Short context under the finding (model, dates). */
  meta?: React.ReactNode
  simulated?: boolean
  actions?: React.ReactNode
  children?: React.ReactNode
}

export function PageHeader({ question, finding, meta, simulated, actions, children }: PageHeaderProps) {
  return (
    <header className="flex flex-col gap-4 px-8 pt-7 pb-6">
      <div className="flex flex-wrap items-start justify-between gap-x-8 gap-y-3">
        <div className="flex max-w-[78ch] min-w-0 flex-col gap-2">
          <div className="flex flex-wrap items-center gap-3">
            <h1 className="font-display text-[30px] leading-[1.1] font-semibold text-ink">{question}</h1>
            {simulated && <SimulatedBadge />}
          </div>
          {finding && <p className="text-[16px] leading-relaxed text-ink-2">{finding}</p>}
          {meta && <p className="text-[13px] text-muted-ink">{meta}</p>}
        </div>
        {actions && <div className="flex shrink-0 flex-wrap items-center gap-2">{actions}</div>}
      </div>
      {children}
    </header>
  )
}

export interface SectionProps {
  title: string
  description?: React.ReactNode
  actions?: React.ReactNode
  children: React.ReactNode
  className?: string
  id?: string
}

/** A titled block of evidence; sections are divided by a hairline, not boxed. */
export function Section({ title, description, actions, children, className, id }: SectionProps) {
  const headingId = id ? `${id}-heading` : undefined
  return (
    <section aria-labelledby={headingId} id={id} className={cn('border-t border-rule px-8 py-7', className)}>
      <div className="mb-5 flex flex-wrap items-end justify-between gap-x-6 gap-y-3">
        <div className="flex max-w-[80ch] flex-col gap-1">
          <h2 id={headingId} className="text-[15px] leading-snug font-semibold text-ink">
            {title}
          </h2>
          {description && <div className="text-[13px] leading-relaxed text-muted-ink">{description}</div>}
        </div>
        {actions && <div className="flex flex-wrap items-center gap-2">{actions}</div>}
      </div>
      {children}
    </section>
  )
}

/** Sub-block inside a section grid, with a small heading. */
export function Block({
  title,
  description,
  children,
  className,
  actions,
}: {
  title: string
  description?: React.ReactNode
  children: React.ReactNode
  className?: string
  actions?: React.ReactNode
}) {
  return (
    <div className={cn('flex min-w-0 flex-col gap-3', className)}>
      <div className="flex items-end justify-between gap-4">
        <div className="flex flex-col gap-0.5">
          <h3 className="text-[13px] font-semibold text-ink">{title}</h3>
          {description && <p className="text-xs leading-relaxed text-muted-ink">{description}</p>}
        </div>
        {actions}
      </div>
      {children}
    </div>
  )
}
