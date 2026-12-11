/** Every saved dataset, newest first: open one, or delete it with all its results. */
import { useMutation, useQueryClient } from '@tanstack/react-query'
import { Trash2 } from 'lucide-react'
import { useState } from 'react'
import { Link } from 'react-router'

import type { ApiError } from '@/api/client'
import * as api from '@/api/endpoints'
import { queryKeys, useDatasets } from '@/api/queries'
import type { DatasetSummary } from '@/api/schema.gen'
import { SimulatedBadge } from '@/components/common/SimulatedBadge'
import { BlockSkeleton, EmptyState, ErrorState, InlineError } from '@/components/common/States'
import { DataTable, type Column } from '@/components/charts/Figure'
import { Badge } from '@/components/ui/badge'
import { Button } from '@/components/ui/button'
import {
  Dialog,
  DialogClose,
  DialogContent,
  DialogDescription,
  DialogFooter,
  DialogHeader,
  DialogTitle,
} from '@/components/ui/dialog'
import { datasetPath, forgetDataset } from '@/lib/dataset-context'
import { formatDateRange, formatDateTime, formatInt } from '@/lib/format'
import { SOURCE_LABELS } from '@/lib/vocabulary'

export function DatasetsTable() {
  const datasets = useDatasets()
  const [toDelete, setToDelete] = useState<DatasetSummary | null>(null)
  const queryClient = useQueryClient()
  const remove = useMutation<void, ApiError, string>({
    mutationFn: api.deleteDataset,
    onSuccess: (_, id) => {
      forgetDataset(id)
      queryClient.removeQueries({ queryKey: queryKeys.dataset(id) })
      void queryClient.invalidateQueries({ queryKey: queryKeys.datasets })
      setToDelete(null)
    },
  })

  if (datasets.isPending) return <BlockSkeleton height={160} />
  if (datasets.error) return <ErrorState error={datasets.error} onRetry={() => void datasets.refetch()} />
  if (datasets.data.length === 0) {
    return <EmptyState title="No datasets yet">Simulate a market, upload files or load a sample above.</EmptyState>
  }

  const columns: Column<DatasetSummary>[] = [
    {
      header: 'Dataset',
      cell: (d) => (
        <Link to={datasetPath(d.id, 'overview')} className="font-medium text-ink underline-offset-4 hover:text-signal hover:underline">
          {d.name}
        </Link>
      ),
    },
    {
      header: 'Source',
      cell: (d) => (d.source === 'simulated' ? <SimulatedBadge compact /> : <Badge variant="outline">{SOURCE_LABELS[d.source]}</Badge>),
    },
    { header: 'Period', cell: (d) => <span className="text-ink-2">{formatDateRange(d.start_date, d.end_date)}</span> },
    { header: 'Frequency', cell: (d) => <span className="text-ink-2 capitalize">{d.frequency}</span> },
    { header: 'Products', numeric: true, cell: (d) => formatInt(d.n_products) },
    { header: 'Rows', numeric: true, cell: (d) => formatInt(d.n_rows) },
    {
      header: 'Analyses run',
      numeric: true,
      cell: (d) => `${d.analyses.filter((a) => a.status === 'ready').length} of ${d.analyses.length}`,
    },
    { header: 'Created', cell: (d) => <span className="text-ink-2">{formatDateTime(d.created_at)}</span> },
    {
      header: 'Actions',
      cell: (d) => (
        <span className="flex justify-end gap-1">
          <Button asChild variant="outline" size="xs">
            <Link to={datasetPath(d.id, 'overview')}>Open</Link>
          </Button>
          <Button variant="ghost" size="xs" aria-label={`Delete ${d.name}`} onClick={() => setToDelete(d)}>
            <Trash2 />
          </Button>
        </span>
      ),
    },
  ]

  return (
    <>
      <DataTable columns={columns} rows={datasets.data} rowKey={(d) => d.id} caption="Datasets" />
      <Dialog open={toDelete !== null} onOpenChange={(open) => !open && setToDelete(null)}>
        <DialogContent>
          <DialogHeader>
            <DialogTitle>Delete {toDelete?.name}?</DialogTitle>
            <DialogDescription>
              The dataset and every result computed from it (drivers, forecasts, validation) are removed. This cannot be undone.
            </DialogDescription>
          </DialogHeader>
          <InlineError error={remove.error} />
          <DialogFooter>
            <DialogClose asChild>
              <Button variant="outline">Keep it</Button>
            </DialogClose>
            <Button variant="destructive" disabled={remove.isPending} onClick={() => toDelete && remove.mutate(toDelete.id)}>
              <Trash2 /> Delete dataset
            </Button>
          </DialogFooter>
        </DialogContent>
      </Dialog>
    </>
  )
}
