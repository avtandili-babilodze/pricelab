/**
 * The route table. The current dataset is part of the URL (/d/:datasetId/drivers), so every
 * page can be bookmarked and survives a reload (the backend serves index.html for these paths).
 */
import type { ComponentType } from 'react'
import { Navigate, type RouteObject } from 'react-router'

import { AppShell } from '@/components/layout/AppShell'
import { DatasetLayout } from '@/components/layout/DatasetLayout'
import { RouteError } from '@/components/layout/RouteError'
import { PageSkeleton } from '@/components/common/States'

type PageModule = { default: ComponentType }

/** Code-split each page; Recharts and the page code load on first visit. */
const page = (load: () => Promise<PageModule>) => async () => ({ Component: (await load()).default })

export const routes: RouteObject[] = [
  {
    path: '/',
    element: <AppShell />,
    errorElement: <RouteError />,
    // Shown while the first page's code-split chunk loads.
    hydrateFallbackElement: <PageSkeleton />,
    children: [
      {
        errorElement: <RouteError />,
        children: [
          { index: true, element: <Navigate to="/data" replace /> },
          { path: 'data', lazy: page(() => import('@/pages/data/DataPage')) },
          {
            path: 'd/:datasetId',
            element: <DatasetLayout />,
            children: [
              { index: true, element: <Navigate to="overview" replace /> },
              { path: 'overview', lazy: page(() => import('@/pages/OverviewPage')) },
              { path: 'drivers', lazy: page(() => import('@/pages/DriversPage')) },
              { path: 'what-if', lazy: page(() => import('@/pages/WhatIfPage')) },
              { path: 'best-price', lazy: page(() => import('@/pages/BestPricePage')) },
              { path: 'competitors', lazy: page(() => import('@/pages/CompetitorsPage')) },
              { path: 'accuracy', lazy: page(() => import('@/pages/AccuracyPage')) },
              { path: 'validation', lazy: page(() => import('@/pages/ValidationPage')) },
              { path: 'export', lazy: page(() => import('@/pages/ExportPage')) },
            ],
          },
          { path: '*', lazy: page(() => import('@/pages/NotFoundPage')) },
        ],
      },
    ],
  },
]
