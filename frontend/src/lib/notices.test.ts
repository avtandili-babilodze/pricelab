import { describe, expect, it } from 'vitest'

import { bySeverity, noticeInfo } from './notices'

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
