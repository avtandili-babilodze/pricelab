/**
 * A small in-memory stand-in for the backend, built only from contract/examples/*.json.
 *
 * It keeps the state the real server keeps (datasets, which analyses have run, jobs), so the UI
 * can be exercised end to end without Python: start a job, poll it (queued -> running ->
 * succeeded), then read the result. Result bodies are the example files unchanged; only ids,
 * states and echoed request fields are filled in, as the real server would.
 */
import cancelJobExample from '@contract/examples/cancel_job.json'
import commitImportExample from '@contract/examples/commit_import.json'
import listDatasetsExample from '@contract/examples/list_datasets.json'
import listJobsExample from '@contract/examples/list_jobs.json'

import type { AnalysisState, DatasetSummary, JobStatus } from '@/api/schema.gen'

type JobKind = JobStatus['kind']
type AnalysisKind = AnalysisState['kind']

/** Progress messages a real job would report, per kind (illustrative). */
const RUNNING_MESSAGES: Record<JobKind, [string, string]> = {
  simulate: ['Building products and prices', 'Simulating demand, stock and competitors'],
  load_sample: ['Reading the sample files', 'Mapping columns to the PriceLab schema'],
  drivers: ['Fitting M1 (controlled GLM)', 'Fitting M2 (censored likelihood)'],
  accuracy: ['Fitting on the training window', 'Scoring the 8-week test window'],
  competitor_forecast: ['Building discount histories', 'Fitting LightGBM and the logistic model'],
  validation: ['Re-simulating markets (scenario 1 of 2)', 'Re-simulating markets (scenario 2 of 2)'],
}

/** The dataset a dataset-creating job produces (the ids used in the examples). */
const CREATED_DATASET: Partial<Record<JobKind, string>> = {
  simulate: 'a1b2c3d4e5f6',
  load_sample: '0a1b2c3d4e5f',
}

interface MockJob {
  status: JobStatus
  polls: number
}

function clone<T>(value: T): T {
  return structuredClone(value)
}

export class MockBackend {
  datasets: DatasetSummary[] = []
  private jobs = new Map<string, MockJob>()
  private counter = 0
  /** Polls a job answers "running" before it succeeds. */
  readonly runningPolls: number

  constructor(runningPolls = 2) {
    this.runningPolls = runningPolls
    this.reset()
  }

  reset(): void {
    this.datasets = clone(listDatasetsExample as DatasetSummary[])
    this.jobs.clear()
    for (const example of listJobsExample as JobStatus[]) {
      this.jobs.set(example.id, { status: clone(example), polls: 0 })
    }
    this.counter = 0
  }

  private nextId(prefix: string): string {
    this.counter += 1
    return `${prefix}${String(this.counter).padStart(9, '0')}`
  }

  dataset(id: string): DatasetSummary | undefined {
    return this.datasets.find((d) => d.id === id)
  }

  /** A dataset known from the examples (used when a job re-creates a deleted one). */
  private exampleDataset(id: string): DatasetSummary | undefined {
    const found = (listDatasetsExample as DatasetSummary[]).find((d) => d.id === id)
    return found ? clone(found) : undefined
  }

  deleteDataset(id: string): boolean {
    const before = this.datasets.length
    this.datasets = this.datasets.filter((d) => d.id !== id)
    return this.datasets.length < before
  }

  analysisState(datasetId: string, kind: AnalysisKind): AnalysisState | undefined {
    return this.dataset(datasetId)?.analyses.find((a) => a.kind === kind)
  }

  // --- Jobs --------------------------------------------------------------------------------

  startJob(kind: JobKind, datasetId: string | null): JobStatus {
    const now = new Date().toISOString()
    const status: JobStatus = {
      id: this.nextId('job'),
      kind,
      state: 'queued',
      progress: 0,
      message: 'Queued',
      dataset_id: datasetId,
      created_at: now,
      started_at: null,
      finished_at: null,
      error: null,
    }
    this.jobs.set(status.id, { status, polls: 0 })
    if (datasetId && kind !== 'simulate' && kind !== 'load_sample') {
      const analysis = this.analysisState(datasetId, kind)
      if (analysis) Object.assign(analysis, { status: 'running', job_id: status.id, error: null })
    }
    return clone(status)
  }

  /** Answer one poll: queued -> running (twice, with progress) -> succeeded. */
  pollJob(jobId: string): JobStatus | undefined {
    const job = this.jobs.get(jobId)
    if (!job) return undefined
    const { status } = job
    if (status.state === 'queued' || status.state === 'running') {
      job.polls += 1
      if (job.polls <= this.runningPolls) {
        const messages = RUNNING_MESSAGES[status.kind]
        Object.assign(status, {
          state: 'running',
          started_at: status.started_at ?? new Date().toISOString(),
          progress: Math.round((job.polls / (this.runningPolls + 1)) * 100) / 100,
          message: messages[Math.min(job.polls - 1, messages.length - 1)],
        })
      } else {
        this.finishJob(job)
      }
    }
    return clone(status)
  }

  private finishJob(job: MockJob): void {
    const { status } = job
    Object.assign(status, {
      state: 'succeeded',
      progress: 1,
      message: 'Done',
      finished_at: new Date().toISOString(),
    })
    const createdId = CREATED_DATASET[status.kind]
    if (createdId) {
      if (!this.dataset(createdId)) {
        const restored = this.exampleDataset(createdId)
        if (restored) this.datasets.unshift(restored)
      }
      status.dataset_id = createdId
      return
    }
    if (status.dataset_id) {
      const analysis = this.analysisState(status.dataset_id, status.kind as AnalysisKind)
      if (analysis) {
        Object.assign(analysis, { status: 'ready', job_id: status.id, updated_at: status.finished_at, error: null })
      }
    }
  }

  cancelJob(jobId: string): JobStatus | undefined {
    const job = this.jobs.get(jobId)
    if (!job) return undefined
    const { status } = job
    if (status.state === 'queued' || status.state === 'running') {
      Object.assign(status, {
        state: 'cancelled',
        message: (cancelJobExample as JobStatus).message,
        finished_at: new Date().toISOString(),
      })
      if (status.dataset_id && status.kind !== 'simulate' && status.kind !== 'load_sample') {
        const analysis = this.analysisState(status.dataset_id, status.kind as AnalysisKind)
        if (analysis?.job_id === status.id) Object.assign(analysis, { status: 'not_run' })
      }
    }
    return clone(status)
  }

  /** Listing also moves active jobs along, as time passes on a real server. */
  listJobs(): JobStatus[] {
    for (const [id, job] of this.jobs) {
      if (job.status.state === 'queued' || job.status.state === 'running') this.pollJob(id)
    }
    return [...this.jobs.values()]
      .map((job) => clone(job.status))
      .sort((a, b) => b.created_at.localeCompare(a.created_at))
  }

  // --- Imports -----------------------------------------------------------------------------

  commitImport(name: string, currency: string | null = 'GEL'): DatasetSummary {
    const created = clone(commitImportExample as DatasetSummary)
    created.id = this.nextId('up')
    created.name = name
    created.price_unit = 'currency'
    created.currency = currency
    created.created_at = new Date().toISOString()
    this.datasets.unshift(created)
    return clone(created)
  }
}
