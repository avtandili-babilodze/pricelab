/**
 * Excel export: one workbook with a sheet per result, the format retail teams already use.
 * The manifest says which sheets have data and, for the others, what to run first.
 */
import { CircleCheck, CircleDashed, Download } from 'lucide-react'
import { Link } from 'react-router'

import { downloadExportUrl } from '@/api/endpoints'
import { useExportManifest } from '@/api/queries'
import type { ExportSheet } from '@/api/schema.gen'
import { PageHeader, PageSheet, Section } from '@/components/common/Page'
import { BlockSkeleton, ErrorState } from '@/components/common/States'
import { Button } from '@/components/ui/button'
import { datasetPath, useCurrentDataset, type DatasetPage } from '@/lib/dataset-context'

/** Where each sheet's result comes from, to link a missing sheet to its page. */
const SHEET_PAGES: Record<string, DatasetPage> = {
  Summary: 'overview',
  Drivers: 'drivers',
  'What-if': 'what-if',
  'Best prices': 'best-price',
  'Competitor forecast': 'competitors',
  Accuracy: 'accuracy',
  Validation: 'validation',
}

export default function ExportPage() {
  const dataset = useCurrentDataset()
  const manifest = useExportManifest(dataset.id)
  const sheets = manifest.data?.sheets ?? []
  const ready = sheets.filter((s) => s.available).length

  const download = manifest.data && (
    <Button asChild variant="signal" size="lg">
      <a href={downloadExportUrl(dataset.id)} download={manifest.data.filename}>
        <Download /> Download workbook
      </a>
    </Button>
  )

  return (
    <PageSheet>
      <PageHeader
        question="What goes into the workbook?"
        simulated={dataset.capabilities.has_truth}
        finding={
          manifest.data
            ? `${ready} of ${sheets.length} sheets have results. The workbook is built from the latest stored results when you download it.`
            : 'One Excel workbook with a sheet per result.'
        }
        meta={manifest.data ? `File name: ${manifest.data.filename}` : undefined}
        actions={download}
      />
      <Section title="Sheets" description="A sheet without results is still included, with a note on what to run first.">
        {manifest.isPending && <BlockSkeleton height={260} />}
        {manifest.error && <ErrorState error={manifest.error} onRetry={() => void manifest.refetch()} />}
        {manifest.data && (
          <ul className="flex max-w-3xl flex-col divide-y divide-rule-soft">
            {sheets.map((sheet) => (
              <SheetRow key={sheet.name} sheet={sheet} datasetId={dataset.id} />
            ))}
          </ul>
        )}
      </Section>
    </PageSheet>
  )
}

function SheetRow({ sheet, datasetId }: { sheet: ExportSheet; datasetId: string }) {
  const page = SHEET_PAGES[sheet.name]
  return (
    <li className="flex items-center gap-4 py-3">
      {sheet.available ? (
        <CircleCheck className="size-5 shrink-0 text-good-ink" aria-hidden />
      ) : (
        <CircleDashed className="size-5 shrink-0 text-faint-ink" aria-hidden />
      )}
      <div className="flex min-w-0 flex-1 flex-col">
        <span className="text-[14px] font-medium text-ink">{sheet.name}</span>
        <span className="text-[13px] text-muted-ink">{sheet.available ? 'Has results' : (sheet.reason ?? 'No results yet')}</span>
      </div>
      {!sheet.available && page && (
        <Button asChild variant="outline" size="sm">
          <Link to={datasetPath(datasetId, page)}>Open {sheet.name}</Link>
        </Button>
      )}
    </li>
  )
}
