import { isFiniteNumber } from './utils'

/** A domain that holds every given value with a little air, optionally including a reference. */
export function niceDomain(values: Array<number | null | undefined>, include: number[] = []): [number, number] {
  const finite = [...values, ...include].filter(isFiniteNumber)
  if (finite.length === 0) return [0, 1]
  let min = Math.min(...finite)
  let max = Math.max(...finite)
  if (min === max) {
    min -= 1
    max += 1
  }
  const air = (max - min) * 0.06
  return [min - air, max + air]
}
