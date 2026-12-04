/**
 * Section registry — orchestrator-owned. Maps each preview section to its REAL
 * feature tab (lazy, reused unchanged from src/features/**). Single source of
 * truth for the nav (shell) and the surface host. The 3 preview agents never
 * edit this file.
 */
import { lazy } from 'react';

import { PAGE_LABELS } from '../navigation/pageLabels';

import type { Section } from './types';

export const SECTIONS: Section[] = [
  {
    id: 'data',
    label: PAGE_LABELS.data,
    group: 'Workflow',
    Component: lazy(() =>
      import('../features/workflow/DataUploadSection').then((m) => ({ default: m.DataUploadSection })),
    ),
  },
  {
    id: 'build',
    label: PAGE_LABELS.build,
    group: 'Workflow',
    Component: lazy(() =>
      import('../features/workflow/UnifiedWorkflowBuilder').then((m) => ({
        default: m.UnifiedWorkflowBuilder,
      })),
    ),
  },
  {
    id: 'exploration',
    label: PAGE_LABELS.exploration,
    group: 'Explore',
    Component: lazy(() =>
      import('../features/dashboard/DataExplorationTab').then((m) => ({
        default: m.DataExplorationTab,
      })),
    ),
  },
  {
    id: 'featureSelection',
    label: PAGE_LABELS.featureSelection,
    group: 'Explore',
    Component: lazy(() => import('../features/featureSelection/FeatureSelectionPage')),
  },
  {
    id: 'recipes',
    label: PAGE_LABELS.recipes,
    group: 'Explore',
    Component: lazy(() => import('../features/recipes/RecipesPage')),
  },
  {
    id: 'details',
    label: PAGE_LABELS.details,
    group: 'Models',
    Component: lazy(() =>
      import('../features/dashboard/ModelDetailsTab').then((m) => ({ default: m.ModelDetailsTab })),
    ),
  },
  {
    id: 'comparison',
    label: PAGE_LABELS.comparison,
    group: 'Models',
    Component: lazy(() =>
      import('../features/dashboard/ModelComparisonTabNew').then((m) => ({
        default: m.ModelComparisonTab,
      })),
    ),
  },
  {
    id: 'forecast',
    label: PAGE_LABELS.forecast,
    group: 'Models',
    Component: lazy(() =>
      import('../features/dashboard/ForecastTab').then((m) => ({ default: m.ForecastTab })),
    ),
  },
  {
    id: 'backtest',
    label: PAGE_LABELS.backtest,
    group: 'Models',
    Component: lazy(() =>
      import('../features/backtest/BacktestTab').then((m) => ({ default: m.BacktestTab })),
    ),
  },
  {
    id: 'explain',
    label: PAGE_LABELS.explain,
    group: 'Models',
    Component: lazy(() =>
      import('../features/explain/ExplainTab').then((m) => ({ default: m.ExplainTab })),
    ),
  },
  {
    id: 'tuning',
    label: PAGE_LABELS.tuning,
    group: 'Analyse',
    Component: lazy(() =>
      import('../features/tuning/components/TuningExplorer').then((m) => ({
        default: m.TuningExplorer,
      })),
    ),
  },
  {
    id: 'whatif',
    label: PAGE_LABELS.whatif,
    group: 'Analyse',
    Component: lazy(() =>
      import('../features/dashboard/WhatIfTab').then((m) => ({ default: m.WhatIfTab })),
    ),
  },
  {
    id: 'optimise',
    label: PAGE_LABELS.optimise,
    group: 'Analyse',
    Component: lazy(() =>
      import('../features/dashboard/OptimiseTab').then((m) => ({ default: m.OptimiseTab })),
    ),
  },
  {
    id: 'reconcile',
    label: PAGE_LABELS.reconcile,
    group: 'Analyse',
    Component: lazy(() =>
      import('../features/dashboard/ReconcileTab').then((m) => ({ default: m.ReconcileTab })),
    ),
  },
  {
    id: 'reports',
    label: PAGE_LABELS.reports,
    group: 'Analyse',
    Component: lazy(() =>
      import('../features/dashboard/ReportsTab').then((m) => ({ default: m.ReportsTab })),
    ),
  },
  {
    id: 'signals',
    label: PAGE_LABELS.signals,
    group: 'Analyse',
    Component: lazy(() =>
      import('../features/dashboard/SignalsTab').then((m) => ({ default: m.SignalsTab })),
    ),
  },
  {
    id: 'experiments',
    label: PAGE_LABELS.experiments,
    group: 'Analyse',
    Component: lazy(() =>
      import('../features/experiments/ExperimentsTab').then((m) => ({ default: m.ExperimentsTab })),
    ),
  },
];
