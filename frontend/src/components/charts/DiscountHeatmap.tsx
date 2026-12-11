/**
 * Heatmap of the competitor discount forecast: one panel per upcoming week, competitors in rows,
 * categories in columns. Colour is one sequential hue (light = unlikely, dark = likely); every
 * cell also prints its value, and hovering or focusing a cell shows the expected depth and the
 * historical base rate for comparison.
 */
import type { DiscountForecastCell } from '@/api/schema.gen'
import { Tooltip, TooltipContent, TooltipTrigger } from '@/components/ui/tooltip'
import { formatDate, formatPct } from '@/lib/format'
import { SEQUENTIAL_GRADIENT, sequentialColor, sequentialTextColor } from '@/lib/sequential'
import { unique } from '@/lib/utils'

export type HeatMetric = 'probability' | 'expected_depth'

/** Expected depth is mapped on 0..maxDepth so the scale uses the full ramp. */
function shade(cell: DiscountForecastCell, metric: HeatMetric, maxDepth: number): number | null {
  if (metric === 'probability') return cell.probability
  return cell.expected_depth === null ? null : cell.expected_depth / maxDepth
}

export function DiscountHeatmap({ cells, metric }: { cells: readonly DiscountForecastCell[]; metric: HeatMetric }) {
  const weeks = unique(cells.map((c) => c.week_start)).sort()
  const competitors = unique(cells.map((c) => c.competitor))
  const categories = unique(cells.map((c) => c.category))
  const maxDepth = Math.max(0.05, ...cells.map((c) => c.expected_depth ?? 0))
  const lookup = new Map(cells.map((c) => [`${c.week_start}|${c.competitor}|${c.category}`, c]))

  return (
    <div className="flex flex-col gap-4">
      <ScaleLegend metric={metric} maxDepth={maxDepth} />
      <div className="grid grid-cols-1 gap-x-10 gap-y-8 2xl:grid-cols-2">
        {weeks.map((week) => (
          <table key={week} className="w-full table-fixed border-separate border-spacing-[3px] text-[12.5px]">
            <caption className="pb-2 text-left text-[13px] font-semibold text-ink">Week of {formatDate(week)}</caption>
            <thead>
              <tr>
                <th className="w-20">
                  <span className="sr-only">Competitor</span>
                </th>
                {categories.map((category) => (
                  <th key={category} scope="col" className="truncate px-1 pb-1 text-left align-bottom text-xs font-medium text-muted-ink" title={category}>
                    {category}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {competitors.map((competitor) => (
                <tr key={competitor}>
                  <th scope="row" className="pr-2 text-left text-xs font-medium whitespace-nowrap text-ink-2">
                    {competitor}
                  </th>
                  {categories.map((category) => {
                    const cell = lookup.get(`${week}|${competitor}|${category}`)
                    if (!cell) {
                      return (
                        <td key={category} className="rounded bg-rule-soft">
                          <span className="sr-only">No forecast</span>
                        </td>
                      )
                    }
                    const t = shade(cell, metric, maxDepth)
                    const value = metric === 'probability' ? formatPct(cell.probability, 0) : formatPct(cell.expected_depth, 1)
                    return (
                      // The button inside carries the cell's full accessible label.
                      // oxlint-disable-next-line jsx-a11y/control-has-associated-label
                      <td key={category} className="p-0">
                        <Tooltip>
                          <TooltipTrigger asChild>
                            <button
                              type="button"
                              className="tabular flex h-11 w-full items-center justify-center rounded text-[13px] font-semibold transition-[filter] hover:brightness-95 focus-visible:ring-[3px] focus-visible:ring-ring/50 focus-visible:outline-none"
                              style={{
                                background: t === null ? 'var(--rule-soft)' : sequentialColor(t),
                                color: t === null ? 'var(--muted-ink)' : sequentialTextColor(t),
                              }}
                              aria-label={`${competitor}, ${category}, week of ${formatDate(week)}: ${formatPct(cell.probability, 0)} chance of a discount, usually ${formatPct(cell.base_rate, 0)}`}
                            >
                              {t === null ? '—' : value}
                            </button>
                          </TooltipTrigger>
                          <TooltipContent className="flex flex-col gap-0.5">
                            <span className="font-semibold">
                              {competitor}, {category}
                            </span>
                            <span>Chance of a discount: {formatPct(cell.probability, 0)}</span>
                            <span>Usually (base rate): {formatPct(cell.base_rate, 0)}</span>
                            <span>Expected depth if they do: {formatPct(cell.expected_depth, 1)}</span>
                          </TooltipContent>
                        </Tooltip>
                      </td>
                    )
                  })}
                </tr>
              ))}
            </tbody>
          </table>
        ))}
      </div>
    </div>
  )
}

function ScaleLegend({ metric, maxDepth }: { metric: HeatMetric; maxDepth: number }) {
  const label = metric === 'probability' ? 'Chance of at least one discount in the week' : 'Expected discount depth, if they discount'
  const hi = metric === 'probability' ? '100%' : formatPct(maxDepth, 0)
  return (
    <div className="flex items-center gap-3 text-xs text-ink-2">
      <span>{label}</span>
      <span className="tabular text-muted-ink">0%</span>
      <span className="h-2.5 w-40 rounded-sm" style={{ background: SEQUENTIAL_GRADIENT }} aria-hidden />
      <span className="tabular text-muted-ink">{hi}</span>
    </div>
  )
}
