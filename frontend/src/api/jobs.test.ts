import { act, waitFor } from '@testing-library/react'
import { http, HttpResponse } from 'msw'
import { describe, expect, it, vi } from 'vitest'

import type { JobStatus } from '@/api/schema.gen'
import { server } from '@/mocks/node'
import { renderHookWithClient } from '@/test/render'

import * as api from './endpoints'
import { isFinalJob, useAnalysisRun, useDatasetJob, useJob } from './jobs'
import { queryKeys } from './queries'

const FAST = 10

describe('useJob', () => {
  it('polls until the job is final, reporting progress on the way, and calls onFinished once', async () => {
    const seed = await api.runDrivers('f6e5d4c3b2a1')
    expect(seed.state).toBe('queued')
    const seen: JobStatus['state'][] = []
    const onFinished = vi.fn<(job: JobStatus) => void>()
    const { result } = renderHookWithClient(() => {
      const handle = useJob(seed.id, { seed, onFinished, intervalMs: FAST })
      if (handle.job && seen.at(-1) !== handle.job.state) seen.push(handle.job.state)
      return handle
    })

    await waitFor(() => expect(result.current.job?.state).toBe('succeeded'))
    expect(seen).toEqual(['queued', 'running', 'succeeded'])
    expect(result.current.isActive).toBe(false)
    expect(result.current.job?.progress).toBe(1)
    expect(onFinished).toHaveBeenCalledTimes(1)
    expect(onFinished.mock.calls[0]?.[0]).toMatchObject({ id: seed.id, state: 'succeeded' })
  })

  it('stops polling once the job is final', async () => {
    const seed = await api.runAccuracy('f6e5d4c3b2a1')
    let polls = 0
    server.use(
      http.get('/api/jobs/:id', () => {
        polls += 1
        return HttpResponse.json({ ...seed, state: 'failed', error: 'Out of memory', message: 'Failed' })
      }),
    )
    const { result } = renderHookWithClient(() => useJob(seed.id, { seed, intervalMs: FAST }))
    await waitFor(() => expect(result.current.job?.state).toBe('failed'))
    const after = polls
    await new Promise((resolve) => setTimeout(resolve, FAST * 8))
    expect(polls).toBe(after)
    expect(result.current.job?.error).toBe('Out of memory')
  })

  it('cancels a running job', async () => {
    const seed = await api.runValidation('a1b2c3d4e5f6')
    // Keep the job running forever so only the cancel can end it.
    server.use(http.get('/api/jobs/:id', () => HttpResponse.json({ ...seed, state: 'running', progress: 0.4, message: 'Working' })))
    const { result } = renderHookWithClient(() => useJob(seed.id, { seed, intervalMs: FAST }))
    await waitFor(() => expect(result.current.job?.state).toBe('running'))
    server.resetHandlers()
    act(() => result.current.cancel())
    await waitFor(() => expect(result.current.job?.state).toBe('cancelled'))
    expect(isFinalJob(result.current.job!)).toBe(true)
  })
})

describe('useAnalysisRun', () => {
  it('starts the job, follows it and refreshes the analysis result when it succeeds', async () => {
    const { result, queryClient } = renderHookWithClient(() => useAnalysisRun('f6e5d4c3b2a1', 'drivers', undefined, FAST))
    const invalidate = vi.spyOn(queryClient, 'invalidateQueries')
    act(() => result.current.start({ models: ['M0', 'M1'] }))
    await waitFor(() => expect(result.current.job?.state).toBe('succeeded'))
    const keys = invalidate.mock.calls.map(([filters]) => JSON.stringify(filters?.queryKey))
    expect(keys).toContain(JSON.stringify(queryKeys.analysis('f6e5d4c3b2a1', 'drivers')))
    // A new drivers fit makes every what-if and best-price answer stale.
    expect(keys).toContain(JSON.stringify(queryKeys.scenarios('f6e5d4c3b2a1')))
    await expect(api.getDrivers('f6e5d4c3b2a1')).resolves.toMatchObject({ primary_model_id: 'M4' })
  })

  it('resumes polling a job the server reports as running', async () => {
    const job = await api.runAccuracy('f6e5d4c3b2a1')
    const dataset = await api.getDataset('f6e5d4c3b2a1')
    expect(dataset.analyses.find((a) => a.kind === 'accuracy')).toMatchObject({ status: 'running', job_id: job.id })
    const { result } = renderHookWithClient(() => useAnalysisRun('f6e5d4c3b2a1', 'accuracy', dataset, FAST))
    await waitFor(() => expect(result.current.job?.state).toBe('succeeded'))
  })
})

describe('useDatasetJob', () => {
  it('hands the new dataset id over when a simulation succeeds', async () => {
    const onCreated = vi.fn<(datasetId: string) => void>()
    const { result } = renderHookWithClient(() => useDatasetJob(() => api.simulateDataset({ seed: 7 }), onCreated, FAST))
    act(() => result.current.start())
    await waitFor(() => expect(onCreated).toHaveBeenCalledWith('a1b2c3d4e5f6'))
  })
})
