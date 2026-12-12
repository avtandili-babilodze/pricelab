/**
 * Upload your own data: one file per table (CSV, XLSX or XLS), a guessed column mapping you can
 * correct, a data-quality report, then a new dataset.
 *
 *   POST /imports/files     -> preview + guessed mapping (per table)
 *   GET  /imports/files/:id -> re-read with another sheet
 *   POST /imports/validate  -> quality report (nothing saved)
 *   POST /imports/commit    -> the dataset
 */
import { useMutation, useQueryClient } from '@tanstack/react-query'
import { CircleCheck, FileUp, ListChecks, Trash2, Upload } from 'lucide-react'
import { useId, useState } from 'react'
import { useNavigate } from 'react-router'

import type { ApiError } from '@/api/client'
import * as api from '@/api/endpoints'
import { queryKeys, useImportSchema } from '@/api/queries'
import type { ImportFilePreview, ImportRequest, TableInfo, ValidationReport } from '@/api/schema.gen'
import { CapabilityList, DegradedList, IssueList } from '@/components/common/Quality'
import { BlockSkeleton, ErrorState, InlineError } from '@/components/common/States'
import { Badge } from '@/components/ui/badge'
import { Button } from '@/components/ui/button'
import { Input } from '@/components/ui/input'
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from '@/components/ui/select'
import { datasetPath } from '@/lib/dataset-context'
import { formatDateRange, formatInt, formatPct } from '@/lib/format'
import { cn } from '@/lib/utils'
import { TABLE_LABELS } from '@/lib/vocabulary'

type TableName = TableInfo['name']

interface TableUpload {
  preview: ImportFilePreview
  mapping: Record<string, string | null>
}

const NOT_MAPPED = '__not_mapped__'

function mappingFrom(preview: ImportFilePreview): Record<string, string | null> {
  return Object.fromEntries(preview.mapping.map((m) => [m.target, m.source]))
}

export function UploadFlow() {
  const schema = useImportSchema()
  const [uploads, setUploads] = useState<Partial<Record<TableName, TableUpload>>>({})
  const [name, setName] = useState('')
  const [checked, setChecked] = useState<{ report: ValidationReport; signature: string } | null>(null)
  const nameId = useId()
  const navigate = useNavigate()
  const queryClient = useQueryClient()

  const tables = schema.data ?? []
  const request: ImportRequest = {
    name: name.trim() || uploads.own_sales?.preview.filename || 'Uploaded data',
    tables: (Object.entries(uploads) as [TableName, TableUpload][]).map(([table, upload]) => ({
      file_id: upload.preview.file_id,
      table,
      sheet: upload.preview.sheet,
      mapping: upload.mapping,
    })),
  }
  const signature = JSON.stringify(request)
  const report = checked?.signature === signature ? checked.report : null
  const stale = checked !== null && checked.signature !== signature

  const missingRequired = tables.flatMap((t) => {
    const upload = uploads[t.name]
    if (!upload) return t.required ? [`${t.name} (file)`] : []
    return t.columns.filter((c) => c.required && !upload.mapping[c.name]).map((c) => `${t.name}.${c.name}`)
  })

  const validate = useMutation<ValidationReport, ApiError, ImportRequest>({
    mutationFn: api.validateImport,
    onSuccess: (result, sent) => setChecked({ report: result, signature: JSON.stringify(sent) }),
  })
  const commit = useMutation<Awaited<ReturnType<typeof api.commitImport>>, ApiError, ImportRequest>({
    mutationFn: api.commitImport,
    onSuccess: (dataset) => {
      void queryClient.invalidateQueries({ queryKey: queryKeys.datasets })
      navigate(datasetPath(dataset.id, 'overview'))
    },
  })

  if (schema.isPending) return <BlockSkeleton height={400} />
  if (schema.error) return <ErrorState error={schema.error} onRetry={() => void schema.refetch()} />

  return (
    <div className="flex flex-col gap-8">
      <ol className="flex flex-col gap-8">
        {tables.map((table) => (
          <li key={table.name}>
            <TablePanel
              table={table}
              upload={uploads[table.name]}
              onChange={(upload) =>
                setUploads((current) => {
                  const next = { ...current }
                  if (upload) next[table.name] = upload
                  else delete next[table.name]
                  return next
                })
              }
            />
          </li>
        ))}
      </ol>

      <div className="flex flex-col gap-5 border-t border-rule pt-6">
        <div className="flex flex-wrap items-end gap-4">
          <div className="flex flex-col gap-1.5">
            <label htmlFor={nameId} className="text-[13px] font-medium text-ink-2">
              Dataset name
            </label>
            <Input
              id={nameId}
              className="w-80"
              value={name}
              placeholder={uploads.own_sales?.preview.filename ?? 'e.g. Tbilisi store 2025'}
              maxLength={80}
              onChange={(e) => setName(e.target.value)}
            />
          </div>
          <Button
            variant={report ? 'outline' : 'default'}
            disabled={missingRequired.length > 0 || validate.isPending}
            onClick={() => validate.mutate(request)}
          >
            <ListChecks /> {validate.isPending ? 'Checking' : 'Check the data'}
          </Button>
          <Button
            variant="signal"
            disabled={!report || !report.ok || commit.isPending}
            onClick={() => commit.mutate(request)}
          >
            <CircleCheck /> {commit.isPending ? 'Creating' : 'Create dataset'}
          </Button>
        </div>
        {missingRequired.length > 0 && (
          <p className="text-[13px] text-muted-ink">
            Still needed before checking: {missingRequired.join(', ')}.
          </p>
        )}
        {stale && <p className="text-[13px] text-warning-ink">The mapping changed since the last check: check again.</p>}
        <InlineError error={validate.error} />
        <InlineError error={commit.error} />
        {report && <ReportView report={report} />}
      </div>
    </div>
  )
}

function TablePanel({
  table,
  upload,
  onChange,
}: {
  table: TableInfo
  upload: TableUpload | undefined
  onChange: (upload: TableUpload | undefined) => void
}) {
  const uploadFile = useMutation<ImportFilePreview, ApiError, File>({
    mutationFn: (file) => api.uploadImportFile(file, table.name),
    onSuccess: (preview) => onChange({ preview, mapping: mappingFrom(preview) }),
  })
  const reread = useMutation<ImportFilePreview, ApiError, string>({
    mutationFn: (sheet) => api.previewImportFile(upload?.preview.file_id ?? '', table.name, sheet),
    onSuccess: (preview) => onChange({ preview, mapping: mappingFrom(preview) }),
  })

  return (
    <section className="flex flex-col gap-4" aria-label={`Table ${table.name}`}>
      <div className="flex flex-wrap items-baseline gap-x-3 gap-y-1">
        <h3 className="flex items-baseline gap-2 text-[14px] font-semibold text-ink">
          {TABLE_LABELS[table.name] ?? table.name}
          <code className="font-mono text-[11.5px] font-normal text-muted-ink">{table.name}</code>
        </h3>
        <Badge variant={table.required ? 'signal' : 'outline'}>{table.required ? 'Required' : 'Optional'}</Badge>
        <span className="text-[13px] text-muted-ink">{table.description}</span>
      </div>

      {!upload ? (
        <FileDrop onFile={(file) => uploadFile.mutate(file)} busy={uploadFile.isPending} tableName={table.name} />
      ) : (
        <div className="flex flex-col gap-4 rounded-lg border border-rule p-4">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div className="flex items-center gap-2.5">
              <FileUp className="size-4 text-muted-ink" aria-hidden />
              <span className="font-medium text-ink">{upload.preview.filename}</span>
              <span className="text-[13px] text-muted-ink">{formatInt(upload.preview.n_rows)} rows</span>
            </div>
            <div className="flex items-center gap-2">
              {upload.preview.sheets.length > 1 && (
                <Select value={upload.preview.sheet ?? undefined} onValueChange={(sheet) => reread.mutate(sheet)}>
                  <SelectTrigger size="sm" aria-label="Sheet">
                    <SelectValue placeholder="Sheet" />
                  </SelectTrigger>
                  <SelectContent>
                    {upload.preview.sheets.map((s) => (
                      <SelectItem key={s} value={s}>
                        Sheet: {s}
                      </SelectItem>
                    ))}
                  </SelectContent>
                </Select>
              )}
              <Button variant="ghost" size="sm" onClick={() => onChange(undefined)}>
                <Trash2 /> Remove
              </Button>
            </div>
          </div>
          <MappingEditor table={table} upload={upload} onChange={(mapping) => onChange({ ...upload, mapping })} />
          <PreviewTable preview={upload.preview} />
        </div>
      )}
      <InlineError error={uploadFile.error ?? reread.error} />
    </section>
  )
}

function FileDrop({ onFile, busy, tableName }: { onFile: (file: File) => void; busy: boolean; tableName: string }) {
  const [over, setOver] = useState(false)
  return (
    // The transparent file input covers the whole zone, so clicking and dropping both use the
    // browser's native file handling.
    <div
      className={cn(
        'relative flex items-center gap-3 rounded-lg border border-dashed px-4 py-4 text-[13px] transition-colors focus-within:ring-[3px] focus-within:ring-ring/40',
        over ? 'border-signal bg-signal-wash' : 'border-input hover:border-faint-ink hover:bg-paper/60',
      )}
    >
      <Upload className="size-4 text-muted-ink" aria-hidden />
      <span className="text-ink-2">
        {busy ? (
          'Reading the file'
        ) : (
          <>
            <span className="font-medium text-signal">Choose a file</span> or drop it here. CSV, XLSX or XLS.
          </>
        )}
      </span>
      <input
        type="file"
        accept=".csv,.xlsx,.xls"
        className="absolute inset-0 cursor-pointer opacity-0"
        aria-label={`File for ${tableName}`}
        disabled={busy}
        onDragEnter={() => setOver(true)}
        onDragLeave={() => setOver(false)}
        onDrop={() => setOver(false)}
        onChange={(e) => {
          const file = e.target.files?.[0]
          if (file) onFile(file)
          e.target.value = ''
        }}
      />
    </div>
  )
}

function MappingEditor({
  table,
  upload,
  onChange,
}: {
  table: TableInfo
  upload: TableUpload
  onChange: (mapping: Record<string, string | null>) => void
}) {
  const confidence = new Map(upload.preview.mapping.map((m) => [m.target, m]))
  const samples = (source: string | null) =>
    source
      ? upload.preview.preview_rows
          .slice(0, 3)
          .map((row) => row[source])
          .filter((v) => v !== null && v !== undefined)
          .map(String)
          .join(', ')
      : ''

  return (
    <table className="w-full text-[13px]">
      <caption className="pb-2 text-left text-xs text-muted-ink">
        Column mapping. The guess is by name similarity; correct anything that looks wrong. * marks required columns.
      </caption>
      <thead>
        <tr className="border-b border-rule text-left text-xs text-muted-ink">
          <th className="py-1.5 pr-3 font-medium">Our column</th>
          <th className="py-1.5 pr-3 font-medium">Your column</th>
          <th className="py-1.5 pr-3 font-medium">Guess confidence</th>
          <th className="py-1.5 font-medium">Sample values</th>
        </tr>
      </thead>
      <tbody>
        {table.columns.map((column) => {
          const source = upload.mapping[column.name] ?? null
          const guess = confidence.get(column.name)
          const missing = column.required && !source
          const guessed = guess && guess.source === source && source !== null
          return (
            <tr key={column.name} className="border-b border-rule-soft align-middle">
              <td className="py-2 pr-3">
                <span className="font-medium text-ink">
                  {column.name}
                  {column.required && (
                    <span className="text-critical-ink" aria-label="required">
                      {' '}
                      *
                    </span>
                  )}
                </span>
                <span className="block max-w-[34ch] text-xs text-muted-ink">{column.description}</span>
              </td>
              <td className="py-2 pr-3">
                <Select
                  value={source ?? NOT_MAPPED}
                  onValueChange={(value) => onChange({ ...upload.mapping, [column.name]: value === NOT_MAPPED ? null : value })}
                >
                  <SelectTrigger size="sm" className={cn('w-48', missing && 'border-critical')} aria-label={`Source column for ${column.name}`} aria-invalid={missing || undefined}>
                    <SelectValue />
                  </SelectTrigger>
                  <SelectContent>
                    <SelectItem value={NOT_MAPPED}>{column.required ? 'Choose a column' : 'Leave empty'}</SelectItem>
                    {upload.preview.columns.map((c) => (
                      <SelectItem key={c} value={c}>
                        {c}
                      </SelectItem>
                    ))}
                  </SelectContent>
                </Select>
              </td>
              <td className="py-2 pr-3">
                {guessed ? (
                  <span className="flex items-center gap-2">
                    <span className="h-1.5 w-14 overflow-hidden rounded-full bg-signal/15" aria-hidden>
                      <span className="block h-full rounded-full bg-signal" style={{ width: `${guess.confidence * 100}%` }} />
                    </span>
                    <span className="tabular text-ink-2">{formatPct(guess.confidence, 0)}</span>
                  </span>
                ) : (
                  <span className="text-xs text-muted-ink">{source ? 'set by you' : 'no match'}</span>
                )}
              </td>
              <td className="max-w-[18rem] truncate py-2 text-xs text-ink-2">{samples(source)}</td>
            </tr>
          )
        })}
      </tbody>
    </table>
  )
}

function PreviewTable({ preview }: { preview: ImportFilePreview }) {
  const rows = preview.preview_rows.slice(0, 6)
  return (
    <details>
      <summary className="cursor-pointer text-[13px] font-medium text-signal select-none hover:underline">
        First rows of the file
      </summary>
      <div className="mt-3 overflow-x-auto">
        <table className="text-xs tabular">
          <thead>
            <tr className="border-b border-rule text-left text-muted-ink">
              {preview.columns.map((c) => (
                <th key={c} className="px-3 py-1.5 font-medium whitespace-nowrap first:pl-0">
                  {c}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {rows.map((row, i) => (
              <tr key={i} className="border-b border-rule-soft">
                {preview.columns.map((c) => (
                  <td key={c} className="px-3 py-1.5 whitespace-nowrap text-ink first:pl-0">
                    {row[c] === null || row[c] === undefined ? '' : String(row[c])}
                  </td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </details>
  )
}

function ReportView({ report }: { report: ValidationReport }) {
  const errors = report.issues.filter((i) => i.severity === 'error').length
  return (
    <section aria-label="Data-quality report" className="flex flex-col gap-5 rounded-lg border border-rule p-5">
      <div className="flex flex-wrap items-baseline gap-x-3 gap-y-1">
        <h3 className="text-[15px] font-semibold text-ink">{report.ok ? 'Ready to create' : 'Fix the errors first'}</h3>
        <span className="text-[13px] text-muted-ink">
          {report.frequency[0]?.toUpperCase()}
          {report.frequency.slice(1)} data, {formatDateRange(report.date_start, report.date_end)},{' '}
          {formatInt(report.n_products)} products,{' '}
          {Object.entries(report.n_rows)
            .map(([table, n]) => `${formatInt(n)} rows of ${table}`)
            .join(', ')}
          .
        </span>
      </div>
      <div className="grid grid-cols-1 gap-x-10 gap-y-6 lg:grid-cols-[minmax(0,1fr)_minmax(0,22rem)]">
        <div className="flex flex-col gap-3">
          <h4 className="text-[13px] font-semibold text-ink">
            Issues{errors > 0 && <span className="text-critical-ink"> ({errors} blocking)</span>}
          </h4>
          {report.issues.length === 0 ? <p className="text-[13px] text-muted-ink">No issues found.</p> : <IssueList issues={report.issues} />}
          <DegradedList sentences={report.degraded} />
        </div>
        <div className="flex flex-col gap-2">
          <h4 className="text-[13px] font-semibold text-ink">Inputs available</h4>
          <CapabilityList capabilities={report.capabilities} />
        </div>
      </div>
    </section>
  )
}
