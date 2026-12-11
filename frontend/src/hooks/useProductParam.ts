import { useSearchParams } from 'react-router'

import type { ProductInfo } from '@/api/schema.gen'

/** The product in ?product=, falling back to the first product. */
export function useProductParam(products: readonly ProductInfo[] | undefined): [string | undefined, (id: string) => void] {
  const [params, setParams] = useSearchParams()
  const requested = params.get('product')
  const valid = products?.some((p) => p.product_id === requested) ? requested : undefined
  const productId = valid ?? products?.[0]?.product_id
  const setProductId = (id: string) =>
    setParams(
      (prev) => {
        const next = new URLSearchParams(prev)
        next.set('product', id)
        return next
      },
      { replace: true },
    )
  return [productId ?? undefined, setProductId]
}
