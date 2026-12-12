/**
 * The upload flow end to end: file -> guessed mapping -> quality report -> new dataset.
 *
 * Only the multipart upload itself is stubbed: under Vitest, jsdom's FormData and File are
 * handed to Node's fetch, which cannot serialise them (the request never completes). Every other
 * step goes through the real client and the MSW mock backend.
 */
import uploadExample from '@contract/examples/upload_import_file.json'
import { screen, waitFor, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { describe, expect, it, vi } from 'vitest'

import type { ImportFilePreview } from '@/api/schema.gen'
import { mockBackend } from '@/mocks/node'
import { renderRoute } from '@/test/render'

vi.mock('@/api/endpoints', async (importOriginal) => {
  const original = await importOriginal<typeof import('@/api/endpoints')>()
  return {
    ...original,
    uploadImportFile: vi.fn<(file: File, table: string) => Promise<ImportFilePreview>>(async (file, table) => ({
      ...(uploadExample as ImportFilePreview),
      filename: file.name,
      table: table as ImportFilePreview['table'],
    })),
  }
})

describe('upload flow', () => {
  it('uploads a sales file, checks it and creates a dataset', async () => {
    const user = userEvent.setup()
    const { router } = renderRoute('/data?source=upload')
    const input = await screen.findByLabelText('File for own_sales', {}, { timeout: 5000 })
    await user.upload(input, new File(['Date,SKU,Qty\n2025-01-06,TV,3\n'], 'my_shop_sales.csv', { type: 'text/csv' }))

    const panel = await screen.findByRole('region', { name: 'Table own_sales' })
    expect(await within(panel).findByText('my_shop_sales.csv')).toBeInTheDocument()
    expect(within(panel).getByRole('combobox', { name: 'Source column for product_id' })).toHaveTextContent('SKU')
    expect(within(panel).getByText('90%')).toBeInTheDocument()

    await user.click(screen.getByRole('button', { name: /Check the data/ }))
    expect(await screen.findByText('Ready to create')).toBeInTheDocument()
    expect(screen.getByText('No competitor data: competitor terms are dropped from the models.')).toBeInTheDocument()

    const create = screen.getByRole('button', { name: /Create dataset/ })
    expect(create).toBeEnabled()
    await user.click(create)
    await waitFor(() => expect(router.state.location.pathname).toMatch(/^\/d\/up\d+\/overview$/), { timeout: 5000 })
    // Lari unless the user picks another currency.
    expect(mockBackend.datasets[0]?.currency).toBe('GEL')
  })

  it('sends the currency chosen for the prices, including any other ISO code', async () => {
    const user = userEvent.setup()
    const { router } = renderRoute('/data?source=upload')
    const input = await screen.findByLabelText('File for own_sales', {}, { timeout: 5000 })
    await user.upload(input, new File(['Date,SKU,Qty\n2025-01-06,TV,3\n'], 'my_shop_sales.csv', { type: 'text/csv' }))
    await screen.findByRole('region', { name: 'Table own_sales' })

    const currency = screen.getByRole('combobox', { name: 'Currency of prices and costs' })
    expect(currency).toHaveTextContent('GEL, Georgian lari (₾)')
    await user.click(currency)
    await user.click(await screen.findByRole('option', { name: 'Other code' }))
    await user.click(screen.getByRole('button', { name: /Check the data/ }))
    expect(await screen.findByText('Ready to create')).toBeInTheDocument()

    // No valid code yet: creating waits for one.
    const create = screen.getByRole('button', { name: /Create dataset/ })
    expect(create).toBeDisabled()
    expect(screen.getByText(/three-letter ISO code/)).toBeInTheDocument()
    await user.type(screen.getByLabelText('ISO currency code'), 'amd')
    expect(screen.getByLabelText('ISO currency code')).toHaveValue('AMD')
    // The currency is not part of the data check, so the report stays valid.
    expect(screen.queryByText(/check again/)).not.toBeInTheDocument()
    expect(create).toBeEnabled()
    await user.click(create)
    await waitFor(() => expect(router.state.location.pathname).toMatch(/^\/d\/up\d+\/overview$/), { timeout: 5000 })
    expect(mockBackend.datasets[0]?.currency).toBe('AMD')
  }, 15_000)

  it('will not check before the required table and columns are mapped', async () => {
    renderRoute('/data?source=upload')
    expect(await screen.findByText(/Still needed before checking: own_sales \(file\)/, {}, { timeout: 5000 })).toBeInTheDocument()
    expect(screen.getByRole('button', { name: /Check the data/ })).toBeDisabled()
  })
})
