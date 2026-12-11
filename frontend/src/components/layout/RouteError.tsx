import { isRouteErrorResponse, Link, useRouteError } from 'react-router'

import { PageSheet } from '@/components/common/Page'
import { EmptyState, ErrorState } from '@/components/common/States'
import { Button } from '@/components/ui/button'

/** Error boundary for routes: a render error or unknown URL never leaves a blank screen. */
export function RouteError() {
  const error = useRouteError()
  if (isRouteErrorResponse(error) && error.status === 404) {
    return (
      <PageSheet className="m-6 px-8">
        <EmptyState
          title="There is no page here"
          action={
            <Button asChild>
              <Link to="/data">Go to data sources</Link>
            </Button>
          }
        >
          Check the address, or start from the data sources.
        </EmptyState>
      </PageSheet>
    )
  }
  return (
    <PageSheet className="m-6 flex flex-col gap-4 px-8 py-8">
      <ErrorState error={error} />
      <div>
        <Button variant="outline" onClick={() => window.location.reload()}>
          Reload the page
        </Button>
      </div>
    </PageSheet>
  )
}
