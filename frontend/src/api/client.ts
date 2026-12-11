/**
 * The HTTP core of the API client: one `request` function on top of fetch, and `ApiError`.
 *
 * Every backend error has the body {"detail": "...", "code": "..."} (see docs/API.md). FastAPI's
 * own request-validation errors may instead carry a list of {loc, msg} items in `detail`; both
 * shapes become an ApiError with a readable `detail`. A network failure (backend down) becomes
 * an ApiError with status 0 and code "network".
 */
import type { ErrorResponse, ValidationError } from './schema.gen'

export const API_BASE = '/api'

/** Error codes from docs/API.md, plus "network" for a request that never got an answer. */
export type ApiErrorCode =
  | 'not_found'
  | 'analysis_not_ready'
  | 'not_simulated'
  | 'conflict'
  | 'invalid_input'
  | 'validation_failed'
  | 'ai_cap_reached'
  | 'ai_failed'
  | 'ai_unavailable'
  | 'internal'
  | 'network'
  | (string & {})

export class ApiError extends Error {
  readonly status: number
  readonly code: ApiErrorCode
  readonly detail: string

  constructor(status: number, code: ApiErrorCode, detail: string) {
    super(detail)
    this.name = 'ApiError'
    this.status = status
    this.code = code
    this.detail = detail
  }
}

/** True when `error` is an ApiError (optionally with the given code). */
export function isApiError(error: unknown, code?: ApiErrorCode): error is ApiError {
  return error instanceof ApiError && (code === undefined || error.code === code)
}

/** The default code for a status when the body carries none. */
function codeForStatus(status: number): ApiErrorCode {
  if (status === 404) return 'not_found'
  if (status === 409) return 'conflict'
  if (status === 422) return 'validation_failed'
  if (status === 402) return 'ai_cap_reached'
  return 'internal'
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null
}

function isValidationErrorList(value: unknown): value is ValidationError[] {
  return Array.isArray(value) && value.every((item) => isRecord(item) && typeof item.msg === 'string')
}

/** Turn any error body into {code, detail}. */
export function parseErrorBody(status: number, body: unknown, fallback: string): ErrorResponse {
  if (isRecord(body)) {
    const code = typeof body.code === 'string' ? body.code : codeForStatus(status)
    if (typeof body.detail === 'string') return { code, detail: body.detail }
    if (isValidationErrorList(body.detail)) {
      const detail = body.detail
        .map((item) => `${item.loc.filter((part) => part !== 'body').join('.')}: ${item.msg}`)
        .join('; ')
      return { code, detail }
    }
  }
  return { code: codeForStatus(status), detail: fallback }
}

/** An absolute URL, so the same code works in the browser and under Node (tests). */
export function apiUrl(path: string): string {
  return new URL(`${API_BASE}${path}`, window.location.href).toString()
}

export interface RequestOptions {
  /** JSON body (sent with Content-Type: application/json). */
  json?: unknown
  /** Multipart body (the browser sets the boundary header). */
  form?: FormData
  query?: Record<string, string | number | null | undefined>
  signal?: AbortSignal
}

/**
 * Send one request to the backend and parse the JSON answer as `T`.
 * 204 No Content resolves to undefined (typed by the caller as `void`).
 */
export async function request<T>(method: string, path: string, options: RequestOptions = {}): Promise<T> {
  const url = new URL(apiUrl(path))
  for (const [key, value] of Object.entries(options.query ?? {})) {
    if (value !== null && value !== undefined) url.searchParams.set(key, String(value))
  }
  const init: RequestInit = { method, signal: options.signal, headers: { Accept: 'application/json' } }
  if (options.json !== undefined) {
    init.body = JSON.stringify(options.json)
    init.headers = { ...init.headers, 'Content-Type': 'application/json' }
  } else if (options.form) {
    init.body = options.form
  }

  let response: Response
  try {
    response = await fetch(url, init)
  } catch (error) {
    if (error instanceof DOMException && error.name === 'AbortError') throw error
    throw new ApiError(0, 'network', 'Cannot reach the PriceLab backend. Is it running on port 8000?')
  }

  if (!response.ok) {
    const body: unknown = await response.json().catch(() => null)
    const { code, detail } = parseErrorBody(
      response.status,
      body,
      response.statusText || `Request failed with status ${response.status}`,
    )
    throw new ApiError(response.status, code, detail)
  }
  if (response.status === 204) return undefined as T
  return (await response.json()) as T
}
