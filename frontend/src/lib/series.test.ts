import { describe, expect, it } from 'vitest'

import type { ProductSeries, SeriesPoint } from '@/api/schema.gen'

import { DAY_MS, dateToMs } from './format'
import { eventsInRange, runsOf, visibleRange, weeklyTotals } from './series'

function point(date: string, patch: Partial<SeriesPoint> = {}): SeriesPoint {
  return {
    date,
    price: 100,
    original_price: 100,
    discount_depth: 0,
    units_sold: 1,
    stock_on_hand: 10,
    is_stockout: false,
    true_demand: 1,
    ...patch,
  }
}

function days(n: number, start = '2025-01-01'): string[] {
  const t0 = dateToMs(start)
  return Array.from({ length: n }, (_, i) => new Date(t0 + i * DAY_MS).toISOString().slice(0, 10))
}

function series(points: SeriesPoint[]): ProductSeries {
  return {
    product: {
      product_id: 'P1',
      name: 'Test',
      category: 'TVs',
      brand: null,
      unit_cost: null,
      n_periods: points.length,
      mean_price: 100,
      mean_units: 1,
      discount_frequency: 0,
      stockout_rate: null,
    },
    points,
    competitors: [],
    events: [],
  }
}

describe('runsOf', () => {
  it('merges consecutive flagged days into [start, end) spans', () => {
    const pts = days(6).map((d, i) => point(d, { discount_depth: [0, 0.1, 0.1, 0, 0.2, 0][i] }))
    const spans = runsOf(pts, (p) => p.discount_depth > 0)
    expect(spans).toEqual([
      { start: dateToMs('2025-01-02'), end: dateToMs('2025-01-04') },
      { start: dateToMs('2025-01-05'), end: dateToMs('2025-01-06') },
    ])
  })
})

describe('weeklyTotals', () => {
  it('sums units and true demand in 7-day blocks and counts stockouts', () => {
    const pts = days(14).map((d, i) => point(d, { units_sold: 2, true_demand: i === 3 ? 5 : 2, is_stockout: i === 3 }))
    const weeks = weeklyTotals(series(pts), dateToMs('2025-01-01'), dateToMs('2025-01-14'))
    expect(weeks).toHaveLength(2)
    expect(weeks[0]).toMatchObject({ units: 14, demand: 17, stockoutDays: 1, days: 7 })
    expect(weeks[1]).toMatchObject({ units: 14, demand: 14, stockoutDays: 0 })
  })

  it('reports demand as unknown when any day lacks it (real data)', () => {
    const pts = days(7).map((d, i) => point(d, { true_demand: i === 0 ? null : 1 }))
    expect(weeklyTotals(series(pts), dateToMs('2025-01-01'), dateToMs('2025-01-07'))[0]?.demand).toBeNull()
  })
})

describe('visibleRange and eventsInRange', () => {
  it('ends the window at the last date and clips it to the data', () => {
    const s = series(days(100).map((d) => point(d)))
    expect(visibleRange(s, '3m')).toEqual([dateToMs('2025-01-10'), dateToMs('2025-04-10')])
    expect(visibleRange(s, '1y')[0]).toBe(dateToMs('2025-01-01'))
  })

  it('keeps only events that overlap the window, with an exclusive end', () => {
    const events = [
      { event: 'a', label: 'A', kind: 'holiday' as const, start: '2025-01-01', end: '2025-01-02' },
      { event: 'b', label: 'B', kind: 'retail' as const, start: '2025-03-01', end: '2025-03-01' },
    ]
    const inside = eventsInRange(events, dateToMs('2025-01-02'), dateToMs('2025-02-01'))
    expect(inside.map((e) => e.event)).toEqual(['a'])
    expect(inside[0]?.endMs).toBe(dateToMs('2025-01-03'))
  })
})
