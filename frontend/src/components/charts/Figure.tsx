/**
 * A chart with its accessible twin. Every figure can switch to a table of the same numbers, so
 * no value is reachable only by hovering and colour never carries meaning alone.
 */
import { BarChart3, Table2 } from 'lucide-react'
import { useId, useState } from 'react'
import type * as React from 'react'

import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from '@/components/ui/table'
import { ToggleGroup, ToggleGroupItem } from '@/components/ui/toggle-group'
import { cn } from '@/lib/utils'

export interface Column<Row> {
  header: string
  cell: (row: Row) => React.ReactNode
  numeric?: boolean
  className?: string
}

export function DataTable<Row>({
  columns,
  rows,
  rowKey,
  className,
  maxHeight,
  caption,
}: {
  columns: readonly Column<Row>[]
  rows: readonly Row[]
  rowKey: (row: Row, index: number) => string
  className?: string
  maxHeight?: number
  caption?: string
}) {
  return (
    <div className={cn(maxHeight && 'overflow-y-auto', className)} style={maxHeight ? { maxHeight } : undefined}>
      <Table>
        {caption && <caption className="sr-only">{caption}</caption>}
        <TableHeader className={cn(maxHeight && 'sticky top-0 bg-surface')}>
          <TableRow className="hover:bg-transparent">
            {columns.map((column) => (
              <TableHead key={column.header} numeric={column.numeric} className={column.className}>
                {column.header}
              </TableHead>
            ))}
          </TableRow>
        </TableHeader>
        <TableBody>
          {rows.map((row, index) => (
            <TableRow key={rowKey(row, index)}>
              {columns.map((column) => (
                <TableCell key={column.header} numeric={column.numeric} className={column.className}>
                  {column.cell(row)}
                </TableCell>
              ))}
            </TableRow>
          ))}
        </TableBody>
      </Table>
    </div>
  )
}

export interface FigureProps<Row> {
  /** Accessible name of the chart. */
  label: string
  legend?: React.ReactNode
  /** Controls shown on the figure's top row, left of the chart/table switch. */
  controls?: React.ReactNode
  children: React.ReactNode
  table: {
    columns: readonly Column<Row>[]
    rows: readonly Row[]
    rowKey: (row: Row, index: number) => string
  }
  /** Muted while a newer answer loads (the previous render holds its frame). */
  stale?: boolean
  className?: string
  footnote?: React.ReactNode
}

export function Figure<Row>({ label, legend, controls, children, table, stale, className, footnote }: FigureProps<Row>) {
  const [view, setView] = useState<'chart' | 'table'>('chart')
  const id = useId()
  return (
    <figure className={cn('flex min-w-0 flex-col gap-3', className)} aria-labelledby={`${id}-label`}>
      <figcaption id={`${id}-label`} className="sr-only">
        {label}
      </figcaption>
      <div className="flex flex-wrap items-center justify-between gap-x-4 gap-y-2">
        <div className="flex min-w-0 flex-wrap items-center gap-x-4 gap-y-2">{legend}</div>
        <div className="flex items-center gap-3">
          {controls}
          <ToggleGroup
            type="single"
            value={view}
            onValueChange={(next) => next && setView(next as 'chart' | 'table')}
            aria-label={`${label}: show as`}
          >
            <ToggleGroupItem value="chart" aria-label="Chart" className="px-2">
              <BarChart3 />
            </ToggleGroupItem>
            <ToggleGroupItem value="table" aria-label="Table" className="px-2">
              <Table2 />
            </ToggleGroupItem>
          </ToggleGroup>
        </div>
      </div>
      <div className={cn('min-w-0 transition-opacity', stale && 'opacity-55')}>
        {view === 'chart' ? (
          children
        ) : (
          <DataTable columns={table.columns} rows={table.rows} rowKey={table.rowKey} maxHeight={420} caption={label} />
        )}
      </div>
      {footnote && <p className="text-xs leading-relaxed text-muted-ink">{footnote}</p>}
    </figure>
  )
}
