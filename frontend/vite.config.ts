import { readFileSync } from 'node:fs'
import { createRequire } from 'node:module'
import { fileURLToPath, URL } from 'node:url'

import tailwindcss from '@tailwindcss/vite'
import react from '@vitejs/plugin-react'
import { defineConfig, type Plugin } from 'vite'

const backend = process.env.PRICELAB_BACKEND ?? 'http://127.0.0.1:8000'

/**
 * `npm run dev:mock` (Vite mode "mock") answers /api from MSW in the browser. MSW needs its
 * service-worker script at the site root; serve it straight from the installed package so the
 * worker always matches the library version and never ends up in the production build.
 */
function mockServiceWorker(): Plugin {
  const require = createRequire(import.meta.url)
  return {
    name: 'pricelab-mock-service-worker',
    apply: 'serve',
    configureServer(server) {
      server.middlewares.use('/mockServiceWorker.js', (_req, res) => {
        res.setHeader('Content-Type', 'application/javascript')
        res.end(readFileSync(require.resolve('msw/mockServiceWorker.js')))
      })
    },
  }
}

// https://vite.dev/config/
export default defineConfig(({ mode }) => ({
  plugins: [react(), tailwindcss(), ...(mode === 'mock' ? [mockServiceWorker()] : [])],
  resolve: {
    alias: {
      '@': fileURLToPath(new URL('./src', import.meta.url)),
      // The shared API examples (contract/examples/*.json), used as mocks.
      '@contract': fileURLToPath(new URL('../contract', import.meta.url)),
    },
  },
  server: {
    // Dev mode: the FastAPI backend serves /api; the Vite dev server proxies to it.
    // Mock mode: MSW answers /api in the browser, so no proxy is needed.
    proxy: mode === 'mock' ? undefined : { '/api': { target: backend, changeOrigin: true } },
    fs: { allow: ['..'] },
  },
  build: {
    // Recharts is one large shared chunk; pages are split per route.
    chunkSizeWarningLimit: 900,
  },
}))
