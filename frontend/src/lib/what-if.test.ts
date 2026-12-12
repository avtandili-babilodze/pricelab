import { describe, expect, it } from 'vitest'

import { parseTypedNumber, priceStep, snapDown, snapUp } from './what-if'

describe('priceStep', () => {
  it('gives cents for small prices and whole lari for large ones', () => {
    expect(priceStep(0.88)).toBe(0.01)
    expect(priceStep(13.38)).toBe(0.1)
    expect(priceStep(192)).toBe(1)
    expect(priceStep(1932)).toBe(5)
  })
})

describe('snapDown and snapUp', () => {
  it('round to the step grid without float dust', () => {
    expect(snapDown(0.6, 0.01)).toBe(0.6)
    expect(snapDown(0.5937, 0.01)).toBe(0.59)
    expect(snapUp(1.25, 0.01)).toBe(1.25)
    expect(snapUp(1.2501, 0.01)).toBe(1.26)
    expect(snapDown(1159.2, 5)).toBe(1155)
    expect(snapUp(2415, 5)).toBe(2415)
    expect(snapUp(8.03, 0.1)).toBe(8.1)
  })
})

describe('parseTypedNumber', () => {
  it('reads numbers, decimal commas and empty input', () => {
    expect(parseTypedNumber('1450')).toBe(1450)
    expect(parseTypedNumber(' 0,6 ')).toBe(0.6)
    expect(parseTypedNumber('.5')).toBe(0.5)
    expect(parseTypedNumber('')).toBeNull()
    expect(parseTypedNumber('  ')).toBeNull()
  })

  it('keeps half-typed or invalid text as a draft (undefined)', () => {
    expect(parseTypedNumber('0.')).toBe(0)
    expect(parseTypedNumber('abc')).toBeUndefined()
    expect(parseTypedNumber('1e400')).toBeUndefined()
    expect(parseTypedNumber('1.2.3')).toBeUndefined()
  })
})
