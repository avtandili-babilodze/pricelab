/**
 * Product picker: a searchable list grouped by category. The chosen product lives in the URL
 * (?product=P001), so a what-if or best-price view can be bookmarked and shared.
 */
import { Check, ChevronsUpDown, Search } from 'lucide-react'
import { useMemo, useState } from 'react'

import type { ProductInfo } from '@/api/schema.gen'
import { Button } from '@/components/ui/button'
import { Popover, PopoverContent, PopoverTrigger } from '@/components/ui/popover'
import { useMoney } from '@/lib/money'
import { cn, groupBy } from '@/lib/utils'

export function ProductPicker({
  products,
  value,
  onChange,
  className,
}: {
  products: readonly ProductInfo[]
  value: string | undefined
  onChange: (productId: string) => void
  className?: string
}) {
  const money = useMoney()
  const [open, setOpen] = useState(false)
  const [search, setSearch] = useState('')
  const current = products.find((p) => p.product_id === value)

  const groups = useMemo(() => {
    const needle = search.trim().toLowerCase()
    const matches = needle
      ? products.filter((p) =>
          [p.name, p.product_id, p.category, p.brand ?? ''].some((field) => field.toLowerCase().includes(needle)),
        )
      : products
    return [...groupBy(matches, (p) => p.category)]
  }, [products, search])

  return (
    <Popover open={open} onOpenChange={setOpen}>
      <PopoverTrigger asChild>
        <Button
          variant="outline"
          aria-expanded={open}
          aria-haspopup="dialog"
          aria-label={`Product: ${current?.name ?? 'none chosen'}`}
          className={cn('h-9 w-[22rem] justify-between gap-3 px-3 font-normal', className)}
        >
          <span className="flex min-w-0 items-baseline gap-2">
            <span className="truncate font-medium text-ink">{current?.name ?? 'Choose a product'}</span>
            {current && <span className="shrink-0 text-xs text-muted-ink">{current.category}</span>}
          </span>
          <ChevronsUpDown className="text-muted-ink" />
        </Button>
      </PopoverTrigger>
      <PopoverContent align="start" className="w-[26rem] p-0">
        <div className="flex items-center gap-2 border-b border-rule px-3">
          <Search className="size-4 text-muted-ink" aria-hidden />
          <input
            autoFocus
            value={search}
            onChange={(event) => setSearch(event.target.value)}
            placeholder="Search by name, id, brand or category"
            aria-label="Search products"
            className="h-10 w-full bg-transparent text-sm outline-none placeholder:text-faint-ink"
          />
        </div>
        <div className="max-h-80 overflow-y-auto p-1">
          {groups.length === 0 && <p className="px-3 py-4 text-sm text-muted-ink">No product matches “{search}”.</p>}
          {groups.map(([category, items]) => (
            <section key={category} aria-label={category}>
              <h4 className="px-2 pt-2 pb-1 text-xs font-medium text-muted-ink">{category}</h4>
              <ul>
                {items.map((product) => (
                  <li key={product.product_id}>
                    <button
                      type="button"
                      aria-current={product.product_id === value ? 'true' : undefined}
                      onClick={() => {
                        onChange(product.product_id)
                        setOpen(false)
                        setSearch('')
                      }}
                      className="flex w-full items-center gap-2 rounded-md px-2 py-1.5 text-left text-sm hover:bg-accent focus-visible:bg-accent focus-visible:outline-none"
                    >
                      <Check className={cn('size-4 shrink-0', product.product_id === value ? 'text-signal' : 'invisible')} />
                      <span className="min-w-0 flex-1 truncate text-ink">{product.name}</span>
                      <span className="tabular shrink-0 text-xs text-muted-ink">{money.format(product.mean_price)}</span>
                    </button>
                  </li>
                ))}
              </ul>
            </section>
          ))}
        </div>
      </PopoverContent>
    </Popover>
  )
}
