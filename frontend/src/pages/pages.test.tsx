/**
 * Route-level tests of the real app on the MSW mock backend: the states a user meets (not run
 * yet, running, unavailable, wrong dataset) and the two flows that create data.
 */
import { screen } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { describe, expect, it } from 'vitest'

import { renderRoute } from '@/test/render'

const SIMULATED = 'a1b2c3d4e5f6'
const SAMPLE = '0a1b2c3d4e5f'
const UPLOAD = 'f6e5d4c3b2a1'

describe('dataset pages', () => {
  it('shows the overview of a simulated dataset with its honesty badge', async () => {
    renderRoute(`/d/${SIMULATED}/overview`)
    // The first visit loads the page's code-split chunk, so allow it a moment.
    expect(await screen.findByRole('heading', { name: 'What is in this data?' }, { timeout: 5000 })).toBeInTheDocument()
    expect(await screen.findByText('231.8K')).toBeInTheDocument()
    expect(screen.getAllByText('Simulated data').length).toBeGreaterThan(0)
  })

  it('offers to run an analysis that has not run, then follows the job to the result', async () => {
    const user = userEvent.setup()
    renderRoute(`/d/${UPLOAD}/drivers`)
    expect(await screen.findByText('The drivers have not been estimated for this dataset yet')).toBeInTheDocument()
    await user.click(screen.getByRole('button', { name: 'Estimate drivers' }))
    expect(await screen.findByText('Running drivers')).toBeInTheDocument()
    expect(await screen.findByText(/Price is the main lever/, {}, { timeout: 8000 })).toBeInTheDocument()
    expect(screen.queryByText('Running drivers')).not.toBeInTheDocument()
  }, 15_000)

  it('asks for the drivers first on What-if when they have not run', async () => {
    renderRoute(`/d/${UPLOAD}/what-if`)
    expect(await screen.findByText('Estimate the drivers first')).toBeInTheDocument()
  })

  it('says plainly when there is no competitor data to forecast', async () => {
    renderRoute(`/d/${SAMPLE}/competitors`)
    expect(await screen.findByText('No competitor data to forecast')).toBeInTheDocument()
  })

  it('limits validation to simulated data', async () => {
    renderRoute(`/d/${SAMPLE}/validation`)
    expect(await screen.findByText('Validation needs simulated data')).toBeInTheDocument()
    expect(screen.getByRole('link', { name: 'Simulate a market' })).toHaveAttribute('href', '/data?source=simulate')
  })

  it('shows validation checks with a pass or fail label, not colour alone', async () => {
    renderRoute(`/d/${SIMULATED}/validation`)
    expect(await screen.findByText('M2 unbiased under censoring')).toBeInTheDocument()
    expect(screen.getAllByText('Pass').length).toBeGreaterThanOrEqual(4)
  })

  it('handles a dataset that does not exist', async () => {
    renderRoute('/d/missing/overview')
    expect(await screen.findByText('This dataset does not exist')).toBeInTheDocument()
  })

  it('lists the export sheets and links the download', async () => {
    renderRoute(`/d/${SIMULATED}/export`)
    const link = await screen.findByRole('link', { name: /Download workbook/ })
    expect(link.getAttribute('href')).toMatch(new RegExp(`/api/datasets/${SIMULATED}/export\\.xlsx$`))
    expect(screen.getByText('Run Validation on the Validation page first.')).toBeInTheDocument()
  })
})

describe('data sources', () => {
  it('prefills the simulator from the server defaults and blocks invalid settings', async () => {
    const user = userEvent.setup()
    renderRoute('/data')
    const epsilon = await screen.findByRole('spinbutton', { name: 'TVs true elasticity' })
    expect(epsilon).toHaveValue(-2.2)
    await user.clear(epsilon)
    await user.type(epsilon, '-0.5')
    expect(await screen.findByText('From -6 to just below -1')).toBeInTheDocument()
    expect(screen.getByRole('button', { name: 'Simulate market' })).toBeDisabled()
  })
})
