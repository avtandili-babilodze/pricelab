import { describe, expect, it } from 'vitest'

import { distinctRange, parseCost } from './best-price'
import { fmt } from './format'

describe('parseCost', () => {
  it('reads decimal points, decimal commas and spaces', () => {
    expect(parseCost('0.6')).toBe(0.6)
    expect(parseCost('0,60')).toBe(0.6)
    expect(parseCost(' 1 426.25 ')).toBe(1426.25)
    expect(parseCost('.5')).toBe(0.5)
  })

  it('rejects empty, zero, negative and non-numbers', () => {
    expect(parseCost('')).toBeNull()
    expect(parseCost('0')).toBeNull()
    expect(parseCost('-3')).toBeNull()
    expect(parseCost('abc')).toBeNull()
    expect(parseCost('1.2.3')).toBeNull()
  })
})

describe('distinctRange', () => {
  const gel = fmt.gel

  it('keeps a range whose ends differ once formatted', () => {
    expect(distinctRange(1483.2, 1519.6, gel)).toEqual([1483.2, 1519.6])
  })

  it('drops a range whose ends print the same', () => {
    expect(distinctRange(1899.6, 1899.6, gel)).toEqual([null, null])
    expect(distinctRange(1899.6, 1899.8, gel)).toEqual([null, null])
  })

  it('drops a range with a missing end', () => {
    expect(distinctRange(null, 2, gel)).toEqual([null, null])
  })
})
