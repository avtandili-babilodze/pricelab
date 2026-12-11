import { Link } from 'react-router'

import { PageSheet } from '@/components/common/Page'
import { EmptyState } from '@/components/common/States'
import { Button } from '@/components/ui/button'

export default function NotFoundPage() {
  return (
    <PageSheet className="px-8">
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
