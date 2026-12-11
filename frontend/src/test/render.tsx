/** Test helpers: render a route of the real app, or a hook, inside fresh providers. */
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { render, renderHook } from '@testing-library/react'
import type * as React from 'react'
import { createMemoryRouter, RouterProvider } from 'react-router'

import { TooltipProvider } from '@/components/ui/tooltip'
import { routes } from '@/routes'

export function testQueryClient(): QueryClient {
  return new QueryClient({
    defaultOptions: {
      // No retries in tests: an error should surface at once.
      queries: { retry: false, staleTime: 0 },
      mutations: { retry: false },
    },
  })
}

export function renderRoute(path: string) {
  const queryClient = testQueryClient()
  const router = createMemoryRouter(routes, { initialEntries: [path] })
  const utils = render(
    <QueryClientProvider client={queryClient}>
      <TooltipProvider>
        <RouterProvider router={router} />
      </TooltipProvider>
    </QueryClientProvider>,
  )
  return { ...utils, router, queryClient }
}

export function withProviders(queryClient: QueryClient) {
  return function Wrapper({ children }: { children: React.ReactNode }) {
    return (
      <QueryClientProvider client={queryClient}>
        <TooltipProvider>{children}</TooltipProvider>
      </QueryClientProvider>
    )
  }
}

export function renderHookWithClient<T>(hook: () => T, queryClient = testQueryClient()) {
  return { ...renderHook(hook, { wrapper: withProviders(queryClient) }), queryClient }
}
