import { http, HttpResponse } from 'msw'
import { describe, expect, it } from 'vitest'

import { server } from '@/mocks/node'

import { ApiError, isApiError, parseErrorBody, request } from './client'
import * as api from './endpoints'
import { shouldRetry } from './queries'

describe('request errors', () => {
  it('turns the backend error body into an ApiError with status, code and detail', async () => {
    // The uploaded example dataset has not run its analyses: the server answers 409.
    const error = await api.getDrivers('f6e5d4c3b2a1').catch((e: unknown) => e)
    expect(error).toBeInstanceOf(ApiError)
    expect(error).toMatchObject({ status: 409, code: 'analysis_not_ready' })
    expect(isApiError(error, 'analysis_not_ready')).toBe(true)
    expect((error as ApiError).detail).toMatch(/Run drivers first/)
  })

  it('reports an unknown dataset as not_found', async () => {
    await expect(api.getDataset('nope')).rejects.toMatchObject({ status: 404, code: 'not_found' })
  })

  it('makes FastAPI validation lists readable', async () => {
    server.use(
      http.post('/api/datasets/simulate', () =>
        HttpResponse.json(
          { detail: [{ loc: ['body', 'n_days'], msg: 'Input should be greater than or equal to 120', type: 'greater_than_equal' }] },
          { status: 422 },
        ),
      ),
    )
    await expect(api.simulateDataset({ n_days: 10 })).rejects.toMatchObject({
      status: 422,
      code: 'validation_failed',
      detail: 'n_days: Input should be greater than or equal to 120',
    })
  })

  it('falls back to the status text when the body is not JSON (e.g. a proxy error)', async () => {
    server.use(http.get('/api/health', () => new HttpResponse('Bad gateway', { status: 502, statusText: 'Bad Gateway' })))
    await expect(api.getHealth()).rejects.toMatchObject({ status: 502, code: 'internal', detail: 'Bad Gateway' })
  })

  it('reports a backend that cannot be reached as a network error', async () => {
    server.use(http.get('/api/health', () => HttpResponse.error()))
    await expect(api.getHealth()).rejects.toMatchObject({ status: 0, code: 'network' })
  })

  it('resolves 204 No Content to undefined', async () => {
    await expect(api.deleteDataset('f6e5d4c3b2a1')).resolves.toBeUndefined()
    await expect(api.getDataset('f6e5d4c3b2a1')).rejects.toMatchObject({ status: 404 })
  })

  it('sends JSON bodies and query parameters', async () => {
    let seen: { body: unknown; sheet: string | null } = { body: null, sheet: null }
    server.use(
      http.post('/api/explain/estimate', async ({ request: req }) => {
        seen = { ...seen, body: await req.json() }
        return HttpResponse.json({})
      }),
      http.get('/api/imports/files/:id', ({ request: req }) => {
        seen = { ...seen, sheet: new URL(req.url).searchParams.get('sheet') }
        return HttpResponse.json({})
      }),
    )
    await api.estimateExplanation({ dataset_id: 'x', page: 'drivers', language: 'ka' })
    await request('GET', '/imports/files/f1', { query: { table: 'own_sales', sheet: 'Sales', skip: null } })
    expect(seen).toEqual({ body: { dataset_id: 'x', page: 'drivers', language: 'ka' }, sheet: 'Sales' })
  })
})

describe('parseErrorBody and retry policy', () => {
  it('defaults the code from the status', () => {
    expect(parseErrorBody(404, null, 'Not Found')).toEqual({ code: 'not_found', detail: 'Not Found' })
    expect(parseErrorBody(402, { detail: 'Cap reached' }, '')).toEqual({ code: 'ai_cap_reached', detail: 'Cap reached' })
  })

  it('never retries answers (4xx) but retries network and server errors twice', () => {
    expect(shouldRetry(0, new ApiError(409, 'analysis_not_ready', ''))).toBe(false)
    expect(shouldRetry(0, new ApiError(0, 'network', ''))).toBe(true)
    expect(shouldRetry(1, new ApiError(500, 'internal', ''))).toBe(true)
    expect(shouldRetry(2, new ApiError(500, 'internal', ''))).toBe(false)
  })
})
