/**
 * Pure helpers that shape chart rows and labels (kept apart from the chart components so React
 * fast refresh works and the logic is easy to test).
 */
import type { FeatureImportance } from '@/api/schema.gen'

function truncate(text: string, max: number): string {
  return text.length <= max ? text : `${text.slice(0, max - 1)}…`
}

/**
 * Break a row label into at most `maxLines` lines of about `maxChars` characters, at spaces;
 * only what still does not fit is cut with an ellipsis. "Rivals' discount depth last week:
 * Rival A" becomes two lines instead of an ambiguous "Rivals' discount depth last week: Rival…".
 * Two lines are balanced ("Weeks to the next retail event / (capped at 8)"), so no word is
 * left alone on the second line.
 */
export function wrapLabel(text: string, maxChars: number, maxLines = 2): string[] {
  const words = text.split(/\s+/).filter(Boolean)
  const whole = words.join(' ')
  if (whole.length <= maxChars) return [whole]
  if (maxLines === 2) {
    let best: [string, string] | null = null
    for (let i = 1; i < words.length; i += 1) {
      const pair: [string, string] = [words.slice(0, i).join(' '), words.slice(i).join(' ')]
      const longest = Math.max(pair[0].length, pair[1].length)
      if (longest <= maxChars && (!best || longest < Math.max(best[0].length, best[1].length))) best = pair
    }
    if (best) return best
  }
  const lines: string[] = []
  let line = ''
  for (const word of words) {
    const next = line ? `${line} ${word}` : word
    if (next.length <= maxChars || !line) line = next
    else {
      lines.push(line)
      line = word
    }
  }
  if (line) lines.push(line)
  if (lines.length > maxLines) {
    const kept = lines.slice(0, maxLines)
    kept[maxLines - 1] = truncate(lines.slice(maxLines - 1).join(' '), maxChars)
    return kept
  }
  return lines.map((l) => truncate(l, maxChars))
}

/** Features shown one by one; the rest are summed into one grey row. */
const TOP_FEATURES = 9

export interface ImportanceRow {
  feature: string
  importance: number
  /** Names folded into an "other features" row. */
  others?: string[]
}

/** The top features, then the long tail (often one row per holiday, each near 0%) as one row. */
export function importanceRows(features: readonly FeatureImportance[], top = TOP_FEATURES): ImportanceRow[] {
  const sorted = [...features].sort((a, b) => b.importance - a.importance)
  if (sorted.length <= top + 1) return sorted
  const rest = sorted.slice(top)
  return [
    ...sorted.slice(0, top),
    {
      feature: `${rest.length} other features`,
      importance: rest.reduce((sum, f) => sum + f.importance, 0),
      others: rest.map((f) => f.feature),
    },
  ]
}
