/**
 * Station presentation metadata for the Spatial Hub.
 *
 * The SECTIONS registry is the single source of truth for which tabs exist and
 * how they route; here we only add HUB-LOCAL presentation: a one-line purpose
 * for each launch card, a per-group colour-blind-safe hue token, and the
 * group's display order. No routing, no duplication of the registry.
 */
import {
  BarChart3,
  Boxes,
  Database,
  GitCompareArrows,
  History,
  Lightbulb,
  Target,
  FlaskConical,
  LineChart,
  type LucideIcon,
  Network,
  ListChecks,
  ChefHat,
  Radio,
  ScrollText,
  SlidersHorizontal,
  Telescope,
  TrendingUp,
  Wand2,
} from 'lucide-react';

import type { SectionGroup, SectionId } from '../../types';

/** Fixed display order for the hub's station groups. */
export const GROUP_ORDER: readonly SectionGroup[] = ['Workflow', 'Explore', 'Models', 'Analyse'];

/** Groups whose stations only become meaningful once a run exists. */
export const RESULT_DEPENDENT_GROUPS: ReadonlySet<SectionGroup> = new Set<SectionGroup>([
  'Models',
  'Analyse',
]);

/**
 * H-P2-6: stations in a result-dependent group that work without a run.
 * SignalsTab uploads its own fundamentals / forwards / settlements tables and
 * starts its own job (verified in features/dashboard/SignalsTab.tsx), so it is
 * never dimmed as "After run". ExperimentsTab reads the stored runs from the
 * backend, so it works with no run loaded too.
 */
export const RESULT_INDEPENDENT_SECTIONS: ReadonlySet<SectionId> = new Set<SectionId>([
  'signals',
  // The run history lists stored runs and is how a past run is loaded.
  'experiments',
]);

/** True when a station only becomes meaningful once a run exists. */
export function isResultDependent(group: SectionGroup, id: SectionId): boolean {
  return RESULT_DEPENDENT_GROUPS.has(group) && !RESULT_INDEPENDENT_SECTIONS.has(id);
}

/**
 * Per-group hue, drawn from the colour-blind-safe --series-* ramp so the four
 * orbital bands stay distinguishable. Used as the station spine + glyph tint.
 */
export const GROUP_COLOR: Record<SectionGroup, string> = {
  Workflow: 'var(--accent-text)',
  Explore: 'var(--series-1)',
  Models: 'var(--series-3)',
  Analyse: 'var(--series-2)',
};

export interface StationMeta {
  icon: LucideIcon;
  /** One-line purpose shown on the launch card. */
  blurb: string;
}

/** Icon + blurb per section. Keyed by the registry's SectionId. */
export const STATION_META: Record<SectionId, StationMeta> = {
  data: {
    icon: Database,
    blurb: 'Upload a series, set roles, and validate the dataset.',
  },
  build: {
    icon: Wand2,
    blurb: 'Configure recipes, models and resampling, then run.',
  },
  exploration: {
    icon: Telescope,
    blurb: 'Inspect the series — seasonality, gaps and structure.',
  },
  details: {
    icon: LineChart,
    blurb: 'Per-model forecasts, residuals and coefficients.',
  },
  comparison: {
    icon: GitCompareArrows,
    blurb: 'Overlay candidate models side by side.',
  },
  forecast: {
    icon: TrendingUp,
    blurb: 'Project fitted models forward with prediction intervals.',
  },
  backtest: {
    icon: History,
    blurb: 'Re-score the fitted models over past data vintages and check for drift.',
  },
  explain: {
    icon: Lightbulb,
    blurb: 'SHAP values, PDP / ICE / ALE curves and a written story of the models.',
  },
  tuning: {
    icon: SlidersHorizontal,
    blurb: 'Trace hyperparameter search and best folds.',
  },
  whatif: {
    icon: BarChart3,
    blurb: 'Probe scenarios against the fitted models.',
  },
  optimise: {
    icon: Target,
    blurb: 'Search predictor bounds for the inputs that give the best prediction.',
  },
  reconcile: {
    icon: Network,
    blurb: 'Reconcile hierarchical and grouped forecasts.',
  },
  reports: {
    icon: ScrollText,
    blurb: 'Assemble narratives and export deliverables.',
  },
  signals: {
    icon: Radio,
    blurb: 'Compare fair values with the forward curve and test price convergence.',
  },
  experiments: {
    icon: FlaskConical,
    blurb: 'Past runs with their data, models and best score. Reopen any of them.',
  },
  featureSelection: {
    icon: ListChecks,
    blurb: 'Compare which columns each feature-selection recipe keeps.',
  },
  recipes: {
    icon: ChefHat,
    blurb: 'Build recipes, recipe grids and templates, and copy the Python.',
  },
};

/** Fallback glyph if a future SectionId arrives without metadata. */
export const FALLBACK_ICON: LucideIcon = Boxes;
