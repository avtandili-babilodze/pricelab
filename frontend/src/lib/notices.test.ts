import { describe, expect, it } from 'vitest'

import { bySeverity, commonCodes, noticeInfo } from './notices'

describe('notice codes', () => {
  it('gives known codes a short plain-English label and a tone', () => {
    expect(noticeInfo('at_guardrail')).toEqual({ label: 'At guardrail', tone: 'info' })
    expect(noticeInfo('current_loss').tone).toBe('warning')
    expect(noticeInfo('holdout_shortened').label).toBe('Shorter test window')
  })

  it('still reads an unknown code as words, at the level the backend gave', () => {
    expect(noticeInfo('brand_new_code')).toEqual({ label: 'Brand new code', tone: 'warning' })
    expect(noticeInfo('brand_new_code', 'info').tone).toBe('info')
  })

  it('labels the newer best-price and what-if codes', () => {
    expect(noticeInfo('zero_current_profit')).toEqual({ label: 'Zero profit today', tone: 'info' })
    expect(noticeInfo('flat_profit')).toEqual({ label: 'Profit is flat', tone: 'info' })
    expect(noticeInfo('cost_assumed')).toEqual({ label: 'Cost assumed', tone: 'info' })
    expect(noticeInfo('stock_from_request').label).toBe('Stock entered by hand')
    expect(noticeInfo('cost_from_request').label).toBe('Cost entered by hand')
  })

  it('recognises a warning about an elasticity near -1 under any likely name', () => {
    for (const code of ['near_unit_elastic', 'unit_elastic', 'elasticity_near_minus_one', 'elasticity_close_to_unit']) {
      expect(noticeInfo(code).label).toBe('Elasticity near −1')
    }
    expect(noticeInfo('near_unit_elastic')).toEqual({ label: 'Elasticity near −1', tone: 'warning' })
    // Matched only by its words, a code keeps the level the backend gave.
    expect(noticeInfo('elasticity_close_to_unit', 'info').tone).toBe('info')
  })

  it('finds the codes most rows share, so a table can show them once', () => {
    const rows = [
      ['near_unit_elastic', 'at_guardrail'],
      ['near_unit_elastic', 'extrapolation'],
      ['near_unit_elastic'],
      ['near_unit_elastic', 'at_guardrail'],
      [],
      ['near_unit_elastic'],
    ]
    expect(commonCodes(rows)).toEqual([{ code: 'near_unit_elastic', count: 5 }])
    expect(commonCodes(rows.slice(0, 3))).toEqual([])
  })

  it('orders errors, then warnings, then notes, keeping the order within a level', () => {
    const notices = [
      { level: 'info' as const, code: 'a' },
      { level: 'warning' as const, code: 'b' },
      { level: 'info' as const, code: 'c' },
      { level: 'error' as const, code: 'd' },
    ]
    expect(bySeverity(notices).map((n) => n.code)).toEqual(['d', 'b', 'a', 'c'])
  })
})
