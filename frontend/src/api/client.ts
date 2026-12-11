/**
 * Minimal typed fetch helper. The full API client (TanStack Query hooks, job polling) is built
 * on top of this in the frontend track.
 */
import type { ErrorResponse } from './schema.gen'

export class ApiError extends Error {
  readonly status: number
  readonly code: string

  constructor(status: number, body: ErrorResponse) {
    super(body.detail)
    this.status = status
    this.code = body.code
  }
}

export async function apiGet<T>(path: string): Promise<T> {
  const response = await fetch(`/api${path}`)
  if (!response.ok) {
    const body = (await response.json().catch(() => null)) as ErrorResponse | null
    throw new ApiError(response.status, body ?? { detail: response.statusText, code: 'internal' })
  }
  return (await response.json()) as T
}
