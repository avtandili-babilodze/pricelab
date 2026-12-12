/**
 * "Explain with AI": a plain-language summary of one page's latest result, written by Claude.
 *
 * Flow: GET /explain/status (button disabled, with the reason, when unavailable) -> choose
 * English or Georgian -> POST /explain/estimate shows the cost and the session spend against
 * the cap (no AI call yet) -> the user confirms -> POST /explain -> the text.
 * The backend sends only a numbers-only summary of the stored result, never the raw data.
 */
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { Languages, Sparkles } from 'lucide-react'
import { useEffect, useState } from 'react'

import { isApiError, type ApiError } from '@/api/client'
import { explainErrorMessage } from '@/lib/errors'
import * as api from '@/api/endpoints'
import { queryKeys, useExplainStatus } from '@/api/queries'
import type { ExplainRequest, ExplainResponse } from '@/api/schema.gen'
import { Button } from '@/components/ui/button'
import { Sheet, SheetContent, SheetDescription, SheetHeader, SheetTitle, SheetTrigger } from '@/components/ui/sheet'
import { Skeleton } from '@/components/ui/skeleton'
import { ToggleGroup, ToggleGroupItem } from '@/components/ui/toggle-group'
import { Tooltip, TooltipContent, TooltipTrigger } from '@/components/ui/tooltip'
import { formatInt, formatUsd } from '@/lib/format'
import { clamp, cn } from '@/lib/utils'

export type ExplainPage = ExplainRequest['page']
type Language = ExplainRequest['language']

export function ExplainButton({ datasetId, page }: { datasetId: string; page: ExplainPage }) {
  const status = useExplainStatus()
  const unavailable = status.data && !status.data.available

  if (unavailable) {
    return (
      <Tooltip>
        <TooltipTrigger asChild>
          {/* aria-disabled rather than disabled: the button stays focusable, so the reason is reachable. */}
          <Button variant="outline" aria-disabled="true" className="cursor-not-allowed opacity-50" onClick={(e) => e.preventDefault()}>
            <Sparkles /> Explain with AI
          </Button>
        </TooltipTrigger>
        <TooltipContent>{status.data?.reason ?? 'AI explanations are unavailable.'}</TooltipContent>
      </Tooltip>
    )
  }

  return (
    <Sheet>
      <SheetTrigger asChild>
        <Button variant="outline" disabled={status.isPending}>
          <Sparkles /> Explain with AI
        </Button>
      </SheetTrigger>
      <SheetContent>
        <ExplainPanel datasetId={datasetId} page={page} />
      </SheetContent>
    </Sheet>
  )
}

const PAGE_NAMES: Record<ExplainPage, string> = {
  drivers: 'Drivers of sales',
  best_price: 'Best price',
  competitor_forecast: 'Competitor forecast',
  accuracy: 'Accuracy',
}

export function ExplainPanel({ datasetId, page }: { datasetId: string; page: ExplainPage }) {
  const [language, setLanguage] = useState<Language>('en')
  const queryClient = useQueryClient()
  const request: ExplainRequest = { dataset_id: datasetId, page, language }

  const estimate = useQuery<Awaited<ReturnType<typeof api.estimateExplanation>>, ApiError>({
    queryKey: queryKeys.explainEstimate(request),
    queryFn: () => api.estimateExplanation(request),
    staleTime: 0,
  })

  const explanation = useMutation<ExplainResponse, ApiError, ExplainRequest>({
    mutationFn: api.explain,
    onSuccess: () => {
      void queryClient.invalidateQueries({ queryKey: queryKeys.explainStatus })
      void queryClient.invalidateQueries({ queryKey: ['explain-estimate'] })
    },
  })

  const result = explanation.data?.language === language ? explanation.data : undefined
  const est = estimate.data

  return (
    <div className="flex h-full flex-col overflow-y-auto">
      <SheetHeader>
        <SheetTitle>Explain with AI</SheetTitle>
        <SheetDescription>
          Claude writes a short, plain-language reading of the {PAGE_NAMES[page]} results. It receives only the numbers
          on this page, never your raw data.
        </SheetDescription>
      </SheetHeader>

      <div className="flex flex-col gap-6 p-6">
        <div className="flex items-center justify-between gap-4">
          <span className="flex items-center gap-2 text-sm font-medium text-ink-2">
            <Languages className="size-4 text-muted-ink" aria-hidden /> Language
          </span>
          <ToggleGroup
            type="single"
            value={language}
            onValueChange={(value) => value && setLanguage(value as Language)}
            aria-label="Explanation language"
          >
            <ToggleGroupItem value="en">English</ToggleGroupItem>
            <ToggleGroupItem value="ka" lang="ka">
              ქართული
            </ToggleGroupItem>
          </ToggleGroup>
        </div>

        <section aria-label="Cost estimate" className="flex flex-col gap-3 rounded-lg border border-rule p-4">
          {estimate.isPending && (
            <div className="flex flex-col gap-2">
              <Skeleton className="h-4 w-40" />
              <Skeleton className="h-3 w-56" />
            </div>
          )}
          {estimate.error && (
            <p role="alert" className="text-[13px] text-critical-ink">
              {explainErrorMessage(estimate.error)}
            </p>
          )}
          {est && (
            <>
              <div className="flex items-baseline justify-between gap-3">
                <span className="text-[13px] text-muted-ink">Estimated cost of this call</span>
                <span className="text-lg font-semibold text-ink">
                  {est.cached ? 'Free (cached)' : `up to ${formatUsd(est.estimated_cost_usd)}`}
                </span>
              </div>
              <p className="text-xs text-muted-ink">
                {est.model}, about {formatInt(est.input_tokens)} input and at most {formatInt(est.max_output_tokens)} output
                tokens.
              </p>
              <SpendMeter spent={est.session_spent_usd} cap={est.session_cap_usd} />
              {!est.within_cap && (
                <p role="alert" className="text-[13px] text-critical-ink">
                  This call could pass the session cap of {formatUsd(est.session_cap_usd)}, so it is blocked.
                </p>
              )}
            </>
          )}
        </section>

        <Button
          variant="signal"
          disabled={!est || !est.within_cap || explanation.isPending}
          onClick={() => explanation.mutate(request)}
        >
          <Sparkles />
          {explanation.isPending
            ? 'Writing the explanation'
            : est?.cached
              ? 'Show the cached explanation'
              : `Write the explanation${est ? ` (up to ${formatUsd(est.estimated_cost_usd)})` : ''}`}
        </Button>

        {explanation.error && (
          <p role="alert" className="rounded-md border border-critical/30 bg-critical/5 p-3 text-[13px] text-ink-2">
            {isApiError(explanation.error) ? explainErrorMessage(explanation.error) : String(explanation.error)}
          </p>
        )}

        {explanation.isPending && <WritingProgress />}

        {result && (
          <article className="flex flex-col gap-3">
            {paragraphs(result.text).map((paragraph, i) => (
              <p key={`${i}-${paragraph.slice(0, 24)}`} lang={result.language} className="max-w-[68ch] text-[15px] leading-relaxed text-ink">
                {paragraph}
              </p>
            ))}
            <p className="text-xs text-muted-ink">
              Written by {result.model}
              {result.cached ? ' (from the cache, free)' : `, cost ${formatUsd(result.cost_usd)}`}. AI text can be wrong:
              check it against the numbers on the page.
            </p>
          </article>
        )}
      </div>
    </div>
  )
}

/** The answer's paragraphs: Claude separates them with blank lines. */
function paragraphs(text: string): string[] {
  return text
    .split(/\n\s*\n/)
    .map((paragraph) => paragraph.trim())
    .filter(Boolean)
}

/** While Claude writes: elapsed seconds (a long answer can take minutes) over a text skeleton. */
function WritingProgress() {
  const [started] = useState(() => Date.now())
  const [now, setNow] = useState(started)
  useEffect(() => {
    const timer = setInterval(() => setNow(Date.now()), 1000)
    return () => clearInterval(timer)
  }, [])
  const seconds = Math.round((now - started) / 1000)
  return (
    <div className="flex flex-col gap-3" aria-busy="true">
      <p className="text-[13px] text-muted-ink" aria-live="polite">
        Claude is writing ({seconds} s). A long answer can take a minute or more.
      </p>
      <div className="flex flex-col gap-2">
        {[0, 1, 2, 3, 4].map((i) => (
          <Skeleton key={i} className={cn('h-3.5', i === 4 ? 'w-2/3' : 'w-full')} />
        ))}
      </div>
    </div>
  )
}

/** Session spend against the cap, as a meter on a lighter track of the same hue. */
function SpendMeter({ spent, cap }: { spent: number; cap: number }) {
  const share = cap > 0 ? clamp(spent / cap, 0, 1) : 1
  return (
    <div className="flex flex-col gap-1.5">
      {/* The sentence below carries the numbers; the bar is the visual twin. */}
      <div className="h-1.5 w-full overflow-hidden rounded-full bg-signal/15" aria-hidden>
        <div className="h-full rounded-full bg-signal" style={{ width: `${share * 100}%` }} />
      </div>
      <p className="text-xs text-muted-ink">
        Spent this session: {formatUsd(spent)} of the {formatUsd(cap)} cap
      </p>
    </div>
  )
}
