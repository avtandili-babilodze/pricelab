import { useEffect, useState } from 'react'

import { apiGet } from '@/api/client'
import type { Health } from '@/api/schema.gen'

type Status = { kind: 'loading' } | { kind: 'ok'; health: Health } | { kind: 'down'; error: string }

/** Phase 0 placeholder: proves the frontend is served and can reach the backend. */
export default function App() {
  const [status, setStatus] = useState<Status>({ kind: 'loading' })

  useEffect(() => {
    apiGet<Health>('/health')
      .then((health) => setStatus({ kind: 'ok', health }))
      .catch((error: unknown) => setStatus({ kind: 'down', error: String(error) }))
  }, [])

  return (
    <main className="mx-auto max-w-xl p-10 font-sans">
      <h1 className="text-3xl font-semibold tracking-tight">PriceLab</h1>
      <p className="mt-2 text-slate-600">Competitor-aware pricing analytics.</p>
      <p className="mt-6" data-testid="backend-status">
        {status.kind === 'loading' && 'Checking the backend…'}
        {status.kind === 'ok' && `backend OK (version ${status.health.version})`}
        {status.kind === 'down' && `backend unreachable: ${status.error}`}
      </p>
    </main>
  )
}
