import { describe, expect, it } from 'vitest'

import { importanceRows, wrapLabel } from './rows'

describe('wrapLabel', () => {
  it('keeps a short label on one line', () => {
    expect(wrapLabel('Black Friday week', 30)).toEqual(['Black Friday week'])
  })

  it('splits a long label into two balanced lines instead of cutting it', () => {
    expect(wrapLabel("Rivals' discount depth last week: Rival A", 36)).toEqual([
      "Rivals' discount depth",
      'last week: Rival A',
    ])
    expect(wrapLabel('Weeks to the next retail event (capped at 8)', 40)).toEqual([
      'Weeks to the next retail',
      'event (capped at 8)',
    ])
  })

  it('cuts only what does not fit on two lines', () => {
    const lines = wrapLabel('Orthodox Easter (Good Friday to Easter Monday) and the days around it', 24)
    expect(lines).toHaveLength(2)
    expect(lines[1]?.endsWith('…')).toBe(true)
  })
})

describe('importanceRows', () => {
  it('folds the long tail of features into one row with their total', () => {
    const features = Array.from({ length: 26 }, (_, i) => ({ feature: `f${i}`, importance: (26 - i) / 351 }))
    const rows = importanceRows(features)
    expect(rows).toHaveLength(10)
    expect(rows[9]?.feature).toBe('17 other features')
    expect(rows[9]?.others).toHaveLength(17)
    expect(rows.reduce((sum, r) => sum + r.importance, 0)).toBeCloseTo(1, 10)
  })

  it('does not fold when there is at most one feature beyond the top', () => {
    const features = Array.from({ length: 10 }, (_, i) => ({ feature: `f${i}`, importance: 0.1 }))
    expect(importanceRows(features)).toHaveLength(10)
  })
})
