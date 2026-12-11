/**
 * Route layout for /d/:datasetId/*: loads the dataset summary once, remembers it as the current
 * dataset, shows its notices (e.g. "No competitor data") and hands it to the page.
 */
import { DatabaseZap } from 'lucide-react'
import { useEffect } from 'react'
import { Link, Outlet, useParams } from 'react-router'

import { isApiError } from '@/api/client'
import { useDataset } from '@/api/queries'
import { NoticeList } from '@/components/common/Notices'
import { PageSheet } from '@/components/common/Page'
import { EmptyState, ErrorState, PageSkeleton } from '@/components/common/States'
import { Button } from '@/components/ui/button'
import { forgetDataset, rememberDataset, type DatasetContext } from '@/lib/dataset-context'

export function DatasetLayout() {
  const { datasetId = '' } = useParams()
  const dataset = useDataset(datasetId)

  useEffect(() => {
    if (dataset.data) rememberDataset(dataset.data.id)
    if (isApiError(dataset.error, 'not_found')) forgetDataset(datasetId)
  }, [dataset.data, dataset.error, datasetId])

  if (dataset.isPending) {
    return (
      <PageSheet>
        <PageSkeleton />
      </PageSheet>
    )
  }
  if (dataset.isError) {
    return (
      <PageSheet className="px-8">
        {isApiError(dataset.error, 'not_found') ? (
          <EmptyState
            icon={<DatabaseZap />}
            title="This dataset does not exist"
            action={
              <Button asChild>
                <Link to="/data">Choose a dataset</Link>
              </Button>
            }
          >
            It may have been deleted. Pick another dataset or create a new one.
          </EmptyState>
        ) : (
          <div className="py-8">
            <ErrorState error={dataset.error} onRetry={() => void dataset.refetch()} />
          </div>
        )}
      </PageSheet>
    )
  }

  const context: DatasetContext = { dataset: dataset.data }
  return (
    <div className="flex flex-col gap-3">
      <NoticeList
        notices={dataset.data.notices}
        hideCodes={['simulated_data']}
        className="rounded-lg border border-rule bg-surface/70 px-4 py-2.5 empty:hidden"
      />
      <Outlet context={context} />
    </div>
  )
}
