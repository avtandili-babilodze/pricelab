/** Real sample datasets: what they are, their licence and size, and a button to load one. */
import { Download, ExternalLink, Play } from 'lucide-react'
import { useNavigate } from 'react-router'

import * as api from '@/api/endpoints'
import { useDatasetJob } from '@/api/jobs'
import { useSamples } from '@/api/queries'
import type { SampleInfo } from '@/api/schema.gen'
import { JobProgress } from '@/components/common/JobProgress'
import { BlockSkeleton, EmptyState, ErrorState, InlineError } from '@/components/common/States'
import { Badge } from '@/components/ui/badge'
import { Button } from '@/components/ui/button'
import { datasetPath } from '@/lib/dataset-context'
import { formatNumber } from '@/lib/format'

export function SamplesList() {
  const samples = useSamples()
  if (samples.isPending) return <BlockSkeleton height={200} />
  if (samples.error) return <ErrorState error={samples.error} onRetry={() => void samples.refetch()} />
  if (samples.data.length === 0) return <EmptyState title="No samples are configured" />
  return (
    <ul className="flex flex-col gap-6">
      {samples.data.map((sample) => (
        <li key={sample.id}>
          <SampleCard sample={sample} />
        </li>
      ))}
    </ul>
  )
}

function SampleCard({ sample }: { sample: SampleInfo }) {
  const navigate = useNavigate()
  const job = useDatasetJob(
    () => api.loadSample(sample.id),
    (datasetId) => navigate(datasetPath(datasetId, 'overview')),
  )
  const busy = job.isActive || job.isStarting
  const size = sample.local ? 'On this computer' : sample.download_mb === null ? 'Downloads on first load' : `Download about ${formatNumber(sample.download_mb, 0)} MB`

  return (
    <article className="flex max-w-4xl flex-col gap-4 rounded-lg border border-rule p-5">
      <div className="flex flex-wrap items-start justify-between gap-4">
        <div className="flex max-w-[64ch] flex-col gap-1.5">
          <h3 className="text-[15px] font-semibold text-ink">{sample.name}</h3>
          <p className="text-[13.5px] leading-relaxed text-ink-2">{sample.description}</p>
        </div>
        <Button onClick={job.start} disabled={busy}>
          {sample.local ? <Play /> : <Download />}
          Load sample
        </Button>
      </div>
      <dl className="grid grid-cols-[auto_1fr] gap-x-6 gap-y-1.5 text-[13px]">
        <dt className="text-muted-ink">Licence</dt>
        <dd className="flex flex-wrap items-center gap-2 text-ink">
          {sample.licence}
          <Badge variant={sample.redistributable ? 'good' : 'outline'}>
            {sample.redistributable ? 'may be bundled' : 'not bundled: downloaded from the source'}
          </Badge>
        </dd>
        <dt className="text-muted-ink">Size</dt>
        <dd className="text-ink">{size}</dd>
        <dt className="text-muted-ink">Source</dt>
        <dd>
          <a href={sample.source_url} target="_blank" rel="noreferrer" className="inline-flex items-center gap-1 text-signal underline-offset-4 hover:underline">
            {new URL(sample.source_url).hostname}
            <ExternalLink className="size-3.5" aria-hidden />
          </a>
        </dd>
      </dl>
      {sample.notes.length > 0 && (
        <ul className="flex flex-col gap-1 text-[13px] text-ink-2">
          {sample.notes.map((note) => (
            <li key={note}>{note}</li>
          ))}
        </ul>
      )}
      <InlineError error={job.startError} />
      {job.job && <JobProgress job={job.job} title={`Loading ${sample.name}`} onCancel={job.cancel} isCancelling={job.isCancelling} />}
    </article>
  )
}
