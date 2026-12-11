import { fileURLToPath, URL } from 'node:url'

import tailwindcss from '@tailwindcss/vite'
import react from '@vitejs/plugin-react'
import { defineConfig } from 'vite'

const backend = process.env.PRICELAB_BACKEND ?? 'http://127.0.0.1:8000'

// https://vite.dev/config/
export default defineConfig({
  plugins: [react(), tailwindcss()],
  resolve: {
    alias: {
      '@': fileURLToPath(new URL('./src', import.meta.url)),
      // The shared API examples (contract/examples/*.json), used as mocks.
      '@contract': fileURLToPath(new URL('../contract', import.meta.url)),
    },
  },
  server: {
    // Dev mode: the FastAPI backend serves /api; the Vite dev server proxies to it.
    proxy: { '/api': { target: backend, changeOrigin: true } },
    fs: { allow: ['..'] },
  },
})
