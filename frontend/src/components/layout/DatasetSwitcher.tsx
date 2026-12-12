import { Check, ChevronsUpDown, Database } from 'lucide-react'
import { Link, useLocation, useNavigate } from 'react-router'

import { useDatasets } from '@/api/queries'
import type { DatasetSummary } from '@/api/schema.gen'
import { Button } from '@/components/ui/button'
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuLabel,
  DropdownMenuSeparator,
  DropdownMenuTrigger,
} from '@/components/ui/dropdown-menu'
import { DATASET_PAGES, datasetPath, type DatasetPage } from '@/lib/dataset-context'
import { formatDateRange, formatInt } from '@/lib/format'
import { SOURCE_LABELS } from '@/lib/vocabulary'

/**
 * Switch dataset while staying on the same page (Drivers stays Drivers). Outside a dataset (the
 * Data page) it names the last opened one, which the navigation links lead to, or invites a
 * choice when there is none.
 */
export function DatasetSwitcher({
  current,
  open,
}: {
  /** The dataset in the URL, or else the last opened one. */
  current: DatasetSummary | undefined
  /** `current` is the dataset in the URL (a dataset page is showing). */
  open: boolean
}) {
  const datasets = useDatasets()
  const navigate = useNavigate()
  const location = useLocation()
  const page = (DATASET_PAGES.find((p) => location.pathname.endsWith(`/${p}`)) ?? 'overview') as DatasetPage

  return (
    <DropdownMenu>
      <DropdownMenuTrigger asChild>
        <Button variant="ghost" className="h-9 max-w-[28rem] gap-2 px-2.5 text-ink" aria-label="Choose dataset">
          <Database className="text-muted-ink" />
          {current && open && <span className="truncate font-semibold">{current.name}</span>}
          {current && !open && (
            <span className="flex min-w-0 items-baseline gap-1.5">
              <span className="font-normal text-muted-ink">Last opened</span>
              <span className="truncate font-semibold">{current.name}</span>
            </span>
          )}
          {!current && <span className="font-normal text-muted-ink">Choose a dataset</span>}
          <ChevronsUpDown className="text-muted-ink" />
        </Button>
      </DropdownMenuTrigger>
      <DropdownMenuContent align="start" className="w-[26rem]">
        <DropdownMenuLabel>Datasets</DropdownMenuLabel>
        {datasets.data?.length === 0 && <p className="px-2 py-2 text-sm text-muted-ink">No datasets yet.</p>}
        {datasets.data?.map((dataset) => (
          <DropdownMenuItem
            key={dataset.id}
            onSelect={() => navigate(datasetPath(dataset.id, page))}
            className="items-start py-2"
          >
            <Check className={dataset.id === current?.id ? 'mt-0.5 text-signal' : 'mt-0.5 invisible'} />
            <span className="flex min-w-0 flex-col">
              <span className="truncate font-medium text-ink">{dataset.name}</span>
              <span className="text-xs text-muted-ink">
                {SOURCE_LABELS[dataset.source]}, {formatInt(dataset.n_products)} products,{' '}
                {formatDateRange(dataset.start_date, dataset.end_date)}
              </span>
            </span>
          </DropdownMenuItem>
        ))}
        <DropdownMenuSeparator />
        <DropdownMenuItem asChild>
          <Link to="/data">Add or manage data</Link>
        </DropdownMenuItem>
      </DropdownMenuContent>
    </DropdownMenu>
  )
}
