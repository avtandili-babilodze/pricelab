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
  })

  it('will not check before the required table and columns are mapped', async () => {
    renderRoute('/data?source=upload')
    expect(await screen.findByText(/Still needed before checking: own_sales \(file\)/, {}, { timeout: 5000 })).toBeInTheDocument()
    expect(screen.getByRole('button', { name: /Check the data/ })).toBeDisabled()
  })
})
