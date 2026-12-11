import { describe, expect, it } from 'vitest'

import { monthTicks, niceScale } from './axis'

describe('niceScale', () => {
  it('encloses the data with round steps', () => {
    const ticks = niceScale(-2.83, -1.07, 6)
    expect(ticks[0]).toBeLessThanOrEqual(-2.83)
    expect(ticks.at(-1)).toBeGreaterThanOrEqual(-1.07)
    expect(ticks).toEqual([-3, -2.5, -2, -1.5, -1])
  })

  it('keeps a bound that sits exactly on a step', () => {
    expect(niceScale(0, 30, 4)).toEqual([0, 10, 20, 30])
  })
})

describe('monthTicks', () => {
  it('returns UTC month starts inside the range', () => {
    const ticks = monthTicks(Date.UTC(2025, 0, 15), Date.UTC(2025, 3, 2))
    expect(ticks).toEqual([Date.UTC(2025, 1, 1), Date.UTC(2025, 2, 1), Date.UTC(2025, 3, 1)])
  })
})
