/**
 * The money unit of the open dataset, for every component under the dataset's pages.
 *
 * The dataset says what its prices are in (`price_unit`, `currency`); the dataset layout puts
 * the matching formatters in this context, and components read them with `useMoney()`. Outside
 * a dataset (the Data page) the default is lari, the simulator's currency.
 */
import { createContext, useContext } from 'react'

import type { DatasetSummary } from '@/api/schema.gen'

import { GEL, moneyFormatter, type Money } from './format'

/** The formatters for a dataset's money, straight from the contract's fields (cached per unit). */
export function moneyOf(dataset: Pick<DatasetSummary, 'price_unit' | 'currency'>): Money {
  return moneyFormatter({ priceUnit: dataset.price_unit, currency: dataset.currency })
}

export const MoneyContext = createContext<Money>(moneyFormatter(GEL))

/** Money formatters in the open dataset's unit: `money.format(1139.05)` -> "₾1,139". */
export function useMoney(): Money {
  return useContext(MoneyContext)
}
