/** MSW for Vitest (Node): the same handlers as the browser mocks, without latency. */
import { setupServer } from 'msw/node'

import { MockBackend } from './backend'
import { createHandlers } from './handlers'

export const mockBackend = new MockBackend()

export const server = setupServer(...createHandlers({ backend: mockBackend }))
