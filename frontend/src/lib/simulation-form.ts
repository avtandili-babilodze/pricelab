/**
 * Client-side checks for the simulator form, mirroring the bounds of SimulationConfig in
 * docs/API.md so the user sees a problem next to the field instead of a 422 after submitting.
 * The server validates again; these checks are a convenience, not the authority.
 */
import type { SimulationConfigOutput } from '@/api/schema.gen'

export type SimulationForm = SimulationConfigOutput

/** Field path -> message, e.g. "categories.2.elasticity" -> "Must be below -1". */
export type FormErrors = Record<string, string>

function within(value: number, lo: number, hi: number): boolean {
  return Number.isFinite(value) && value >= lo && value <= hi
}

export function validateSimulationForm(form: SimulationForm): FormErrors {
  const errors: FormErrors = {}
  if (!Number.isInteger(form.seed) || !within(form.seed, 0, 2_147_483_647)) errors.seed = 'A whole number from 0'
  if (!/^\d{4}-\d{2}-\d{2}$/.test(form.start_date)) errors.start_date = 'Pick a date'
  if (!within(form.n_days, 120, 1460)) errors.n_days = 'Between 120 and 1,460 days'
  if (!within(form.n_products, 12, 1000)) errors.n_products = 'Between 12 and 1,000 products'
  if (form.categories.length < 1) errors.categories = 'At least one category'
  if (form.categories.length > 12) errors.categories = 'At most 12 categories'

  const names = new Set<string>()
  form.categories.forEach((c, i) => {
    const at = (field: string) => `categories.${i}.${field}`
    const name = c.name.trim()
    if (name.length < 1 || name.length > 40) errors[at('name')] = '1 to 40 characters'
    else if (names.has(name.toLowerCase())) errors[at('name')] = 'Names must differ'
    names.add(name.toLowerCase())
    // ε must be below -1: otherwise raising the price always raises profit and no best price exists.
    if (!(c.elasticity < -1 && c.elasticity >= -6)) errors[at('elasticity')] = 'From -6 to just below -1'
    if (!within(c.cross_elasticity, 0, 3)) errors[at('cross_elasticity')] = 'From 0 to 3'
    if (!(c.price_low > 0)) errors[at('price_low')] = 'Above 0'
    if (!(c.price_high > 0)) errors[at('price_high')] = 'Above 0'
    else if (c.price_high <= c.price_low) errors[at('price_high')] = 'Above the low price'
    if (!(c.weight > 0)) errors[at('weight')] = 'Above 0'
  })

  if (form.competitors.length > 8) errors.competitors = 'At most 8 competitors'
  const rivals = new Set<string>()
  form.competitors.forEach((c, i) => {
    const at = (field: string) => `competitors.${i}.${field}`
    const name = c.name.trim()
    if (name.length < 1 || name.length > 40) errors[at('name')] = '1 to 40 characters'
    else if (rivals.has(name.toLowerCase())) errors[at('name')] = 'Names must differ'
    rivals.add(name.toLowerCase())
    if (!(c.price_index > 0.5 && c.price_index < 1.5)) errors[at('price_index')] = 'Between 0.5 and 1.5'
    if (!within(c.stockout_rate, 0, 0.5)) errors[at('stockout_rate')] = 'From 0 to 0.5'
  })

  if (!within(form.holiday_strength, 0, 3)) errors.holiday_strength = 'From 0 to 3'
  if (!within(form.price_endogeneity, 0, 2)) errors.price_endogeneity = 'From 0 to 2'
  if (!within(form.cost_shock_sd, 0, 0.3)) errors.cost_shock_sd = 'From 0 to 0.3'
  if (!within(form.competitor_stockout_effect, 0, 2)) errors.competitor_stockout_effect = 'From 0 to 2'
  if (!within(form.demand_shock_ar, 0, 0.95)) errors.demand_shock_ar = 'From 0 to 0.95'
  if (!within(form.demand_shock_sd, 0, 1)) errors.demand_shock_sd = 'From 0 to 1'
  if (!(form.dispersion > 0 && form.dispersion <= 100)) errors.dispersion = 'Above 0, at most 100'
  return errors
}

/** A new category row with sensible true parameters. */
export function newCategory(index: number): SimulationForm['categories'][number] {
  return { name: `Category ${index + 1}`, elasticity: -2, cross_elasticity: 0.6, price_low: 100, price_high: 1000, weight: 1 }
}

/** A new competitor row; personalities alternate so both behaviours are represented. */
export function newCompetitor(index: number): SimulationForm['competitors'][number] {
  return {
    name: `Rival ${String.fromCharCode(65 + index)}`,
    personality: index % 2 === 0 ? 'leader' : 'follower',
    price_index: 1,
    stockout_rate: 0.08,
  }
}
