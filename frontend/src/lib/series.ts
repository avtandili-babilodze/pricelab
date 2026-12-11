/**
 * Pure transforms of a product's daily history for the Overview charts: visible range, runs of
 * discounted or sold-out days (drawn as shaded bands), weekly totals of sales and true demand.
 */
import type { CalendarEvent, ProductSeries } from '@/api/schema.gen'

import { DAY_MS, dateToMs } from './format'

export type RangePreset = '3m' | '6m' | '1y' | 'all'

export const RANGE_DAYS: Record<RangePreset, number | null> = { '3m': 91, '6m': 182, '1y': 365, all: null }

/** [start, end] in epoch ms for a preset, ending at the last date of the data. */
export function visibleRange(series: ProductSeries, preset: RangePreset): [number, number] {
  const first = series.points[0]
  const last = series.points.at(-1)
  if (!first || !last) return [0, 0]
  const end = dateToMs(last.date)
  const days = RANGE_DAYS[preset]
  const start = days === null ? dateToMs(first.date) : Math.max(dateToMs(first.date), end - (days - 1) * DAY_MS)
  return [start, end]
}

export interface Span {
  start: number
  /** Exclusive end (the day after the last day of the run). */
  end: number
}

/** Maximal runs of consecutive days where `flag` holds, as [start, end) spans in epoch ms. */
export function runsOf<T extends { date: string }>(points: readonly T[], flag: (point: T) => boolean): Span[] {
  const spans: Span[] = []
  let current: Span | null = null
  for (const point of points) {
    const t = dateToMs(point.date)
    if (flag(point)) {
      if (current && t - current.end < DAY_MS / 2) current.end = t + DAY_MS
      else {
        current = { start: t, end: t + DAY_MS }
        spans.push(current)
      }
    } else {
      current = null
    }
  }
  return spans
}

/** Calendar events overlapping [start, end], with their span in epoch ms (end exclusive). */
export function eventsInRange(events: readonly CalendarEvent[], start: number, end: number) {
  return events
    .map((event) => ({ ...event, startMs: dateToMs(event.start), endMs: dateToMs(event.end) + DAY_MS }))
    .filter((event) => event.endMs > start && event.startMs <= end)
}

export interface WeekTotal {
  /** Midpoint of the week, in epoch ms (where the bar is drawn). */
  t: number
  weekStart: number
  units: number
  /** Total true demand; null unless every day of the week has it (simulated data). */
  demand: number | null
  stockoutDays: number
  days: number
}

/** Weekly totals of units sold and true demand, in 7-day blocks counted from `start`. */
export function weeklyTotals(series: ProductSeries, start: number, end: number): WeekTotal[] {
  const weeks = new Map<number, WeekTotal>()
  for (const point of series.points) {
    const t = dateToMs(point.date)
    if (t < start || t > end) continue
    const index = Math.floor((t - start) / (7 * DAY_MS))
    const weekStart = start + index * 7 * DAY_MS
    let week = weeks.get(index)
    if (!week) {
      week = { t: weekStart + 3.5 * DAY_MS, weekStart, units: 0, demand: 0, stockoutDays: 0, days: 0 }
      weeks.set(index, week)
    }
    week.units += point.units_sold
    week.demand = week.demand !== null && point.true_demand !== null ? week.demand + point.true_demand : null
    week.stockoutDays += point.is_stockout ? 1 : 0
    week.days += 1
  }
  return [...weeks.values()].sort((a, b) => a.t - b.t)
}
