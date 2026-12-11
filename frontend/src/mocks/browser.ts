/** MSW in the browser, for `npm run dev:mock` (no backend needed). */
import { setupWorker } from 'msw/browser'

import { createHandlers } from './handlers'

export const worker = setupWorker(...createHandlers({ latencyMs: 220 }))

export async function startMockWorker(): Promise<void> {
  await worker.start({
    // Only /api is mocked; fonts, modules and images go to the Vite dev server untouched.
    onUnhandledRequest: 'bypass',
    quiet: true,
  })
}
