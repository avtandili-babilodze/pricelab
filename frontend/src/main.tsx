import { StrictMode } from 'react'
import { createRoot } from 'react-dom/client'

import './index.css'
import App from './App.tsx'

/** `npm run dev:mock` (mode "mock") answers /api from contract/examples via MSW in the browser. */
async function startMocksIfRequested(): Promise<void> {
  if (import.meta.env.MODE !== 'mock') return
  const { startMockWorker } = await import('./mocks/browser')
  await startMockWorker()
}

void startMocksIfRequested().then(() => {
  createRoot(document.getElementById('root')!).render(
    <StrictMode>
      <App />
    </StrictMode>,
  )
})
