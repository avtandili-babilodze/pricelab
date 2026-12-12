/**
 * Long-running work: start a job, poll it about once a second until its state is final, allow
 * cancel, then refresh whatever the job produced.
 *
 *   POST /.../analyses/drivers   -> JobStatus {state: "queued"}
 *   GET  /jobs/{id}  (every ~1 s) -> running, progress 0..1, message
 *   ...                           -> succeeded | failed | cancelled
 *   then GET the result (here: invalidate its query, so whoever shows it refetches).
 *
 * The polling lives in TanStack Query (`refetchInterval` returns false once the job is final),
 * so every component watching the same job id shares one request per second.
 */
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { useEffect, useRef, useState } from 'react'

import type { ApiError } from './client'
import * as api from './endpoints'
import { queryKeys, type AnalysisKind } from './queries'
import type { DatasetSummary, DriversConfig, JobStatus } from './schema.gen'

export const FINAL_JOB_STATES: ReadonlySet<JobStatus['state']> = new Set(['succeeded', 'failed', 'cancelled'])

export function isFinalJob(job: Pick<JobStatus, 'state'>): boolean {
  return FINAL_JOB_STATES.has(job.state)
}

export const JOB_POLL_INTERVAL_MS = 1000

export interface UseJobOptions {
  /** The JobStatus the start endpoint returned; shown until the first poll answers. */
  seed?: JobStatus | null
  /** Called once when the job reaches a final state. */
  onFinished?: (job: JobStatus) => void
  intervalMs?: number
}

export interface JobHandle {
  job: JobStatus | undefined
  isActive: boolean
  error: ApiError | null
  cancel: () => void
  isCancelling: boolean
}

/** Poll one job until it is final; `jobId = null` watches nothing. */
export function useJob(jobId: string | null, options: UseJobOptions = {}): JobHandle {
  const { seed, onFinished, intervalMs = JOB_POLL_INTERVAL_MS } = options
  const queryClient = useQueryClient()

  const query = useQuery<JobStatus, ApiError>({
    queryKey: queryKeys.job(jobId ?? ''),
    queryFn: () => api.getJob(jobId ?? ''),
    enabled: jobId !== null,
    initialData: seed && seed.id === jobId ? seed : undefined,
    // A seeded job is stale at once, so the first poll goes out immediately.
    initialDataUpdatedAt: 0,
    staleTime: (q) => (q.state.data && isFinalJob(q.state.data) ? Infinity : 0),
    refetchInterval: (q) => (q.state.data && isFinalJob(q.state.data) ? false : intervalMs),
    refetchIntervalInBackground: true,
  })

  // Fire onFinished exactly once per job, from an effect (never during render).
  const onFinishedRef = useRef(onFinished)
  useEffect(() => {
    onFinishedRef.current = onFinished
  }, [onFinished])
  const finishedFor = useRef<string | null>(null)
  const job = query.data
  useEffect(() => {
    if (job && isFinalJob(job) && finishedFor.current !== job.id) {
      finishedFor.current = job.id
      onFinishedRef.current?.(job)
    }
  }, [job])

  const cancel = useMutation<JobStatus, ApiError, string>({
    mutationFn: api.cancelJob,
    onSuccess: (status) => queryClient.setQueryData(queryKeys.job(status.id), status),
  })

  return {
    job,
    isActive: job !== undefined && !isFinalJob(job),
    error: query.error,
    cancel: () => {
      if (jobId) cancel.mutate(jobId)
    },
    isCancelling: cancel.isPending,
  }
}

// --- Analyses ----------------------------------------------------------------------------------

export interface AnalysisConfigMap {
  drivers: DriversConfig
  accuracy: api.AccuracyRequest
  competitor_forecast: api.CompetitorForecastRequest
  validation: api.ValidationRequest
}

const analysisRunners: {
  [K in AnalysisKind]: (datasetId: string, config: AnalysisConfigMap[K]) => Promise<JobStatus>
} = {
  drivers: api.runDrivers,
  accuracy: api.runAccuracy,
  competitor_forecast: api.runCompetitorForecast,
  validation: api.runValidation,
}

export interface AnalysisRun<K extends AnalysisKind> extends JobHandle {
  start: (config: AnalysisConfigMap[K]) => void
  isStarting: boolean
  startError: ApiError | null
}

/** The job id of an analysis the server reports as running (to resume polling after a reload). */
export function runningJobId(dataset: DatasetSummary | undefined, kind: AnalysisKind): string | null {
  const state = dataset?.analyses.find((analysis) => analysis.kind === kind)
  return state?.status === 'running' ? state.job_id : null
}

/**
 * Start an analysis job and follow it. When it finishes, the dataset summary and the analysis
 * result are refetched; a new drivers fit also invalidates every what-if and best-price answer.
 */
export function useAnalysisRun<K extends AnalysisKind>(
  datasetId: string,
  kind: K,
  dataset?: DatasetSummary,
  intervalMs?: number,
): AnalysisRun<K> {
  const queryClient = useQueryClient()
  const [started, setStarted] = useState<JobStatus | null>(null)
  const jobId = started?.id ?? runningJobId(dataset, kind)

  const start = useMutation<JobStatus, ApiError, AnalysisConfigMap[K]>({
    mutationFn: (config) => analysisRunners[kind](datasetId, config),
    onSuccess: (job) => {
      queryClient.setQueryData(queryKeys.job(job.id), job)
      setStarted(job)
      // The jobs menu (header) learns about the new job now, not when it finishes.
      void queryClient.invalidateQueries({ queryKey: queryKeys.jobs })
    },
  })

  const handle = useJob(jobId, {
    seed: started,
    intervalMs,
    onFinished: (job) => {
      void queryClient.invalidateQueries({ queryKey: queryKeys.dataset(datasetId), exact: true })
      void queryClient.invalidateQueries({ queryKey: queryKeys.datasets })
      void queryClient.invalidateQueries({ queryKey: queryKeys.jobs })
      void queryClient.invalidateQueries({ queryKey: queryKeys.exportManifest(datasetId) })
      if (job.state === 'succeeded') {
        void queryClient.invalidateQueries({ queryKey: queryKeys.analysis(datasetId, kind) })
        if (kind === 'drivers') void queryClient.invalidateQueries({ queryKey: queryKeys.scenarios(datasetId) })
      }
    },
  })

  return {
    ...handle,
    start: (config) => start.mutate(config),
    isStarting: start.isPending,
    startError: start.error,
  }
}

// --- Jobs that create a dataset (simulate, load a sample) --------------------------------------

export interface DatasetJob extends JobHandle {
  start: () => void
  isStarting: boolean
  startError: ApiError | null
}

/**
 * Start a job that produces a new dataset and call `onCreated(datasetId)` when it succeeds.
 * `startJob` is the POST (simulate or load sample) with its arguments already bound.
 */
export function useDatasetJob(
  startJob: () => Promise<JobStatus>,
  onCreated: (datasetId: string) => void,
  intervalMs?: number,
): DatasetJob {
  const queryClient = useQueryClient()
  const [started, setStarted] = useState<JobStatus | null>(null)

  const start = useMutation<JobStatus, ApiError, void>({
    mutationFn: startJob,
    onSuccess: (job) => {
      queryClient.setQueryData(queryKeys.job(job.id), job)
      setStarted(job)
      // The jobs menu (header) learns about the new job now, not when it finishes.
      void queryClient.invalidateQueries({ queryKey: queryKeys.jobs })
    },
  })

  const handle = useJob(started?.id ?? null, {
    seed: started,
    intervalMs,
    onFinished: (job) => {
      void queryClient.invalidateQueries({ queryKey: queryKeys.datasets })
      void queryClient.invalidateQueries({ queryKey: queryKeys.jobs })
      if (job.state === 'succeeded' && job.dataset_id) onCreated(job.dataset_id)
    },
  })

  return {
    ...handle,
    start: () => start.mutate(),
    isStarting: start.isPending,
    startError: start.error,
  }
}
