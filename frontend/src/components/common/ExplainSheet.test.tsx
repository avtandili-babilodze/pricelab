import { render, screen, waitFor } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { http, HttpResponse } from 'msw'
import { describe, expect, it } from 'vitest'

import { server } from '@/mocks/node'
import { testQueryClient, withProviders } from '@/test/render'

import { ExplainButton } from './ExplainSheet'

/** Render the page button and open the side sheet, as a user would. */
async function renderPanel() {
  const Wrapper = withProviders(testQueryClient())
  render(
    <Wrapper>
      <ExplainButton datasetId="a1b2c3d4e5f6" page="drivers" />
    </Wrapper>,
  )
  const user = userEvent.setup()
  const open = await screen.findByRole('button', { name: /Explain with AI/ })
  await waitFor(() => expect(open).toBeEnabled())
  await user.click(open)
  return user
}

describe('Explain with AI', () => {
  it('shows the cost and session spend before any call, then the explanation', async () => {
    const user = await renderPanel()
    expect(await screen.findByText('up to $0.032')).toBeInTheDocument()
    expect(screen.getByText('Spent this session: $0.050 of the $1.00 cap')).toBeInTheDocument()
    await user.click(screen.getByRole('button', { name: /Write the explanation/ }))
    expect(await screen.findByText(/These results come from simulated data/)).toHaveAttribute('lang', 'en')
  })

  it('writes Georgian text marked as Georgian, so the Georgian font is used', async () => {
    const user = await renderPanel()
    await user.click(await screen.findByRole('radio', { name: 'ქართული' }))
    await user.click(await screen.findByRole('button', { name: /Write the explanation/ }))
    const text = await screen.findByText(/სიმულირებულ/)
    expect(text).toHaveAttribute('lang', 'ka')
  })

  it.each([
    [402, 'ai_cap_reached', /session spending cap is reached/],
    [502, 'ai_failed', /did not return an explanation/],
    [503, 'ai_unavailable', /not available/],
  ])('explains a %i (%s) instead of failing silently', async (status, code, message) => {
    server.use(http.post('/api/explain', () => HttpResponse.json({ detail: 'Detail from the server.', code }, { status })))
    const user = await renderPanel()
    await user.click(await screen.findByRole('button', { name: /Write the explanation/ }))
    expect(await screen.findByText(message)).toBeInTheDocument()
  })

  it('disables the button and gives the reason when no API key is set', async () => {
    server.use(
      http.get('/api/explain/status', () =>
        HttpResponse.json({ available: false, reason: 'No ANTHROPIC_API_KEY is set.', model: 'm', session_spent_usd: 0, session_cap_usd: 1 }),
      ),
    )
    const Wrapper = withProviders(testQueryClient())
    render(
      <Wrapper>
        <ExplainButton datasetId="a1b2c3d4e5f6" page="accuracy" />
      </Wrapper>,
    )
    // While the status loads the button is plainly disabled; once known it says why it is off.
    await waitFor(() => expect(screen.getByRole('button', { name: /Explain with AI/ })).toHaveAttribute('aria-disabled', 'true'))
    const user = userEvent.setup()
    await user.hover(screen.getByRole('button', { name: /Explain with AI/ }))
    expect((await screen.findAllByText('No ANTHROPIC_API_KEY is set.')).length).toBeGreaterThan(0)
  })
})
