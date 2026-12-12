/**
 * Route layout for /d/:datasetId/*: loads the dataset summary once, remembers it as the current
 * dataset, sets the unit money is shown in, shows what the dataset lacks (e.g. "No competitor
 * data") and hands it to the page.
 */
import { ChevronRight, DatabaseZap } from 'lucide-react'
import { useEffect } from 'react'
import { Link, Outlet, useLocation, useParams } from 'react-router'

import { isApiError } from '@/api/client'
import { useDataset } from '@/api/queries'
import type { Notice } from '@/api/schema.gen'
import { NoticeList } from '@/components/common/Notices'
import { PageSheet } from '@/components/common/Page'
import { EmptyState, ErrorState, PageSkeleton } from '@/components/common/States'
import { Button } from '@/components/ui/button'
import { forgetDataset, moneyUnitOf, rememberDataset, type DatasetContext } from '@/lib/dataset-context'
import { setMoneyUnit } from '@/lib/format'
import { DATASET_DESCRIPTION_CODES } from '@/lib/notices'

export function DatasetLayout() {
  const { datasetId = '' } = useParams()
  const dataset = useDataset(datasetId)
  const onOverview = useLocation().pathname.endsWith('/overview')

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

  // Set during render (idempotent), so the page's first paint already formats in the right unit.
  setMoneyUnit(moneyUnitOf(dataset.data))
  const context: DatasetContext = { dataset: dataset.data }
  const notices = dataset.data.notices
  const limits = notices.filter((notice) => !DATASET_DESCRIPTION_CODES.includes(notice.code))
  const notes = notices.filter((notice) => notice.code === 'dataset_note')
  return (
    <div className="flex flex-col gap-3">
      {(limits.length > 0 || (notes.length > 0 && !onOverview)) && (
        <div className="flex flex-col gap-1.5 rounded-lg border border-rule bg-surface/70 px-4 py-2.5">
          <NoticeList notices={limits} />
          {!onOverview && <DatasetNotes notes={notes} />}
        </div>
      )}
      <Outlet context={context} />
    </div>
  )
}

/** The dataset's own notes (where it came from, what was changed), folded away on result pages. */
function DatasetNotes({ notes }: { notes: readonly Notice[] }) {
  if (notes.length === 0) return null
  return (
    <details className="group text-[13px]">
      <summary className="flex w-fit cursor-pointer list-none items-center gap-1.5 text-muted-ink select-none hover:text-ink [&::-webkit-details-marker]:hidden">
        <ChevronRight className="size-3.5 transition-transform group-open:rotate-90" aria-hidden />
        {notes.length === 1 ? '1 note about this data' : `${notes.length} notes about this data`}
      </summary>
      <NoticeList notices={notes} className="mt-1.5 pl-5" />
    </details>
  )
}
