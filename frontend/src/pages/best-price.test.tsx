/**
 * The Best price page on the MSW mock backend: money in the dataset's unit, the near-optimal
 * sentence, the profit gain with and without a percentage, and the cost share the category table
 * sends for products without a unit cost.
 */
import bestPriceExample from '@contract/examples/run_best_price.json'
import bestPriceTableExample from '@contract/examples/run_best_price_table.json'
import { screen, waitFor, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { http, HttpResponse } from 'msw'
import { describe, expect, it } from 'vitest'

import type { BestPriceResult, BestPriceTable, BestPriceTableRequest } from '@/api/schema.gen'
import { mockBackend, server } from '@/mocks/node'
import { renderRoute } from '@/test/render'

const SIMULATED = 'a1b2c3d4e5f6'
const SAMPLE = '0a1b2c3d4e5f'

/** Records the body of every category-table request, then lets the mock answer it. */
function recordTableRequests(): BestPriceTableRequest[] {
  const bodies: BestPriceTableRequest[] = []
  server.use(
    http.post('/api/datasets/:datasetId/best-price/table', async ({ request }) => {
      bodies.push((await request.clone().json()) as BestPriceTableRequest)
      return undefined
    }),
  )
  return bodies
}

describe('best price', () => {
  it('says which prices earn within 1% of the best, and shows the profit gain', async () => {
    renderRoute(`/d/${SIMULATED}/best-price?product=P001`)
    expect(
      await screen.findByText('Any price from ₾1,355 to ₾1,367 earns within 1% of the best profit.', {}, { timeout: 5000 }),
    ).toBeInTheDocument()
    expect(screen.getByText('Profit gain')).toBeInTheDocument()
    expect(screen.getByText('+₾1,009')).toBeInTheDocument()
    expect(screen.getByText(/Expected profit changes by \+30\.1% \(\+16\.6% to \+42\.1%\), \+₾1,009 over 7 days\./)).toBeInTheDocument()
  })

  it('shows the gain as an amount when today earns no profit (no percentage change)', async () => {
    const zeroProfit: BestPriceResult = {
      ...(bestPriceExample as BestPriceResult),
      current_profit: { mean: 0, lo: 0, hi: 0, level: 0.95 },
      profit_change_pct: null,
      profit_gain: { mean: 412.5, lo: 280.1, hi: 530.9, level: 0.95 },
      notices: [
        {
          level: 'info',
          code: 'zero_current_profit',
          message: "Today's price equals the unit cost, so today's profit is zero; the gain is shown as an amount, not a percentage.",
        },
      ],
    }
    server.use(http.post('/api/datasets/:datasetId/best-price', () => HttpResponse.json(zeroProfit)))
    renderRoute(`/d/${SIMULATED}/best-price?product=P001`)

    expect(await screen.findByText(/only covers the unit cost, so it earns no profit/, {}, { timeout: 5000 })).toBeInTheDocument()
    expect(screen.getByText(/earn ₾413 \(₾280 to ₾531\) over 7 days/)).toBeInTheDocument()
    expect(screen.getByText('+₾413')).toBeInTheDocument()
    expect(screen.getByText('no % change: no profit today')).toBeInTheDocument()
    expect(screen.getByText('+₾280 to +₾531')).toBeInTheDocument()
    expect(screen.queryByText('NaN', { exact: false })).not.toBeInTheDocument()
  })

  it('prices products without a cost at an assumed share of the list price, and sends that share', async () => {
    const user = userEvent.setup()
    const bodies = recordTableRequests()
    renderRoute(`/d/${SAMPLE}/best-price`)

    const share = await screen.findByLabelText('Assume unit cost =', {}, { timeout: 5000 })
    expect(share).toHaveValue('60')
    // Every cost is assumed: one note says so, in the sample's list-price units (no currency sign).
    expect(await screen.findByText(/every cost below is assumed: 60% of the list price/)).toBeInTheDocument()
    const table = screen.getByRole('table', { name: 'Best price by product' })
    expect(within(table).getAllByLabelText('683, assumed').length).toBeGreaterThan(0)
    expect(bodies.at(-1)?.default_cost_share).toBe(0.6)

    await user.clear(share)
    await user.type(share, '50')
    await waitFor(() => expect(bodies.at(-1)?.default_cost_share).toBe(0.5))
    expect(await within(table).findAllByLabelText('570, assumed')).not.toHaveLength(0)
    expect(screen.getByText(/every cost below is assumed: 50% of the list price/)).toBeInTheDocument()
  })

  it('names a warning most rows share once, and marks the rows with a small icon instead of a chip', async () => {
    const example = bestPriceTableExample as BestPriceTable
    const table: BestPriceTable = {
      ...example,
      rows: example.rows.map((row, i) => ({ ...row, warning_codes: i === 0 ? ['near_unit_elastic', 'current_loss'] : ['near_unit_elastic'] })),
    }
    server.use(http.post('/api/datasets/:datasetId/best-price/table', () => HttpResponse.json(table)))
    renderRoute(`/d/${SIMULATED}/best-price?product=P001`)

    expect(await screen.findByText(/Most products share these warnings/, {}, { timeout: 5000 })).toBeInTheDocument()
    expect(screen.getByText(`${table.rows.length} of ${table.rows.length}`)).toBeInTheDocument()
    const grid = screen.getByRole('table', { name: 'Best price by product' })
    // No row carries the shared warning as a chip; the one rare warning still does.
    expect(within(grid).queryAllByText('Elasticity near −1', { selector: '[data-slot="badge"]' })).toHaveLength(0)
    expect(within(grid).getAllByTitle('Elasticity near −1')).toHaveLength(table.rows.length)
    expect(within(grid).getByText('Loss at today’s price', { selector: '[data-slot="badge"]' })).toBeInTheDocument()
  })

  it('sends no cost share when every product has a cost', async () => {
    const bodies = recordTableRequests()
    renderRoute(`/d/${SIMULATED}/best-price?product=P001`)
    await screen.findByRole('table', { name: 'Best price by product' }, { timeout: 5000 })
    expect(screen.queryByLabelText('Assume unit cost =')).not.toBeInTheDocument()
    expect(bodies.length).toBeGreaterThan(0)
    expect(bodies.every((body) => !('default_cost_share' in body))).toBe(true)
  })
})

describe('money in the dataset currency', () => {
  it('prints an upload in dollars when it was imported in USD', async () => {
    const created = mockBackend.commitImport('US shop', 'USD')
    renderRoute(`/d/${created.id}/overview`)
    // Overview revenue from the example (231.8K units, revenue 148.9M) carries the dollar sign.
    expect(await screen.findByText('$148.9M', {}, { timeout: 5000 })).toBeInTheDocument()
  })

  it('prints other codes after the number', async () => {
    const dram = mockBackend.commitImport('Yerevan shop', 'AMD')
    renderRoute(`/d/${dram.id}/overview`)
    // The sign-less code follows a no-break space, which the text matcher reads as a space.
    expect(await screen.findByText('148.9M AMD', {}, { timeout: 5000 })).toBeInTheDocument()
  })

  it('prints amounts bare when the currency is unknown', async () => {
    const unknown = mockBackend.commitImport('Old shop', null)
    renderRoute(`/d/${unknown.id}/overview`)
    expect(await screen.findByText('148.9M', {}, { timeout: 5000 })).toBeInTheDocument()
    expect(screen.getByText('currency not given at import')).toBeInTheDocument()
  })
})
