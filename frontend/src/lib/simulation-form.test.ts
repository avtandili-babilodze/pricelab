import defaults from '@contract/examples/get_simulation_defaults.json'
import { describe, expect, it } from 'vitest'

import { newCategory, newCompetitor, validateSimulationForm, type SimulationForm } from './simulation-form'

const base = defaults as SimulationForm

describe('validateSimulationForm', () => {
  it('accepts the server defaults', () => {
    expect(validateSimulationForm(base)).toEqual({})
  })

  it('requires elasticities strictly below -1 (otherwise no best price exists)', () => {
    const form = structuredClone(base)
    form.categories[0]!.elasticity = -1
    expect(validateSimulationForm(form)).toHaveProperty('categories.0.elasticity')
  })

  it('checks price ranges, duplicate names and empty inputs', () => {
    const form = structuredClone(base)
    form.categories[1]!.price_high = form.categories[1]!.price_low
    form.categories[2]!.name = form.categories[0]!.name
    form.n_days = Number.NaN
    const errors = validateSimulationForm(form)
    expect(errors['categories.1.price_high']).toBe('Above the low price')
    expect(errors['categories.2.name']).toBe('Names must differ')
    expect(errors.n_days).toBeDefined()
  })

  it('creates new rows that are valid on their own', () => {
    const form = { ...structuredClone(base), categories: [newCategory(0)], competitors: [newCompetitor(0), newCompetitor(1)] }
    expect(validateSimulationForm(form)).toEqual({})
    expect(form.competitors.map((c) => c.personality)).toEqual(['leader', 'follower'])
  })
})
