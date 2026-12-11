/** Plain-language messages for API errors, by their stable error code. */
import { isApiError, type ApiError } from '@/api/client'

/** What to tell the user about an error, by its code. */
export function describeError(error: unknown): { title: string; detail: string } {
  if (isApiError(error)) {
    switch (error.code) {
      case 'network':
        return { title: 'The backend is not reachable', detail: error.detail }
      case 'not_found':
        return { title: 'Not found', detail: error.detail }
      case 'not_simulated':
        return { title: 'Needs simulated data', detail: error.detail }
      case 'validation_failed':
      case 'invalid_input':
        return { title: 'Some inputs are not valid', detail: error.detail }
      default:
        return { title: error.status >= 500 ? 'The server failed' : 'Request refused', detail: error.detail }
    }
  }
  return { title: 'Something went wrong', detail: error instanceof Error ? error.message : String(error) }
}

/** What to say for each AI failure, by error code (402, 502, 503 in docs/API.md). */
export function explainErrorMessage(error: ApiError): string {
  switch (error.code) {
    case 'ai_cap_reached':
      return `The session spending cap is reached, so no call was made. ${error.detail}`
    case 'ai_failed':
      return `Claude did not return an explanation. Nothing was charged for a failed call; try again in a moment. (${error.detail})`
    case 'ai_unavailable':
      return `AI explanations are not available: ${error.detail}`
    case 'analysis_not_ready':
      return 'There is no result on this page to explain yet. Run the analysis first.'
    default:
      return error.detail
  }
}
