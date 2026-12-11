import { Play } from 'lucide-react'

import { useAnalysisRun } from '@/api/jobs'
import type { DatasetSummary } from '@/api/schema.gen'
import { Button } from '@/components/ui/button'

import { JobProgress } from './JobProgress'
import { EmptyState, InlineError } from './States'

/**
 * What-if and Best price predict with the fitted demand model, so they answer 409
 * "analysis_not_ready" until the drivers analysis has run. This state offers to run it here.
 */
export function NeedsDrivers({ dataset, what }: { dataset: DatasetSummary; what: string }) {
  const run = useAnalysisRun(dataset.id, 'drivers', dataset)
  return (
    <div className="border-t border-rule px-8 pb-8">
      <EmptyState
        title="Estimate the drivers first"
        action={
          <Button onClick={() => run.start({})} disabled={run.isActive || run.isStarting}>
            <Play /> Estimate drivers
          </Button>
        }
      >
        {what} uses the fitted demand model (elasticities, event lifts and their uncertainty). Run the drivers analysis
        once for this dataset; the answer then takes a moment.
      </EmptyState>
      {run.job && (run.isActive || run.job.state !== 'succeeded') && (
        <JobProgress job={run.job} title="Estimating drivers" onCancel={run.cancel} isCancelling={run.isCancelling} />
      )}
      <InlineError error={run.startError} />
    </div>
  )
}
