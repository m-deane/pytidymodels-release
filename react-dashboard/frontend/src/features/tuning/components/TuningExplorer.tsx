/**
 * TuningExplorer - Interactive hyperparameter tuning and model configuration explorer
 *
 * Supports two modes:
 * 1. **Tuning mode**: When combinations have varying hyperparameters (params != {})
 *    - Scatter plots of hyperparameter value vs metric score, optionally faceted
 *      by workflow, model type or group. Panels are keyed by level AND by the
 *      kind of number (tuning resamples vs final fit), so the two never share
 *      an axis.
 *    - Parallel coordinates chart for multi-dimensional exploration
 *    - Parameter importance analysis
 * 2. **Configuration mode**: When all params are empty (model comparison without tuning)
 *    - Grouped bar chart comparing metric values across models
 *    - Model/workflow-focused table view
 *    - Group and model filters
 *
 * Both modes share:
 * - Sortable table of all evaluated configurations
 * - Best configuration and 1-SE rule cards
 * - Top 5 vs Bottom 5 comparison
 * - CSV export
 *
 * Data source: the `GET /results/{job_id}/tune_landscape` backend endpoint,
 * which serialises every evaluated hyperparameter combination (falling back to
 * reconstructing a landscape from cv_results / model_stats). When a run has no
 * tuning results the endpoint returns `available: false` and the tab renders its
 * "No Tuning Results Available" empty state.
 */

import { useState, useEffect, useMemo, useCallback } from 'react';
import {
  chipIsOn,
  chipsOnCount,
  passesChipFilter,
  shownWorkflows,
  toggleChip,
  workflowSelections,
  type ChipFilter,
  type WorkflowSelection,
} from './tuningSelections';
// TU-A: SafePlot purges Plotly on unmount, so a mid-render tab switch can't
// crash with the `_plots` deref. Every chart in this tab uses it.
import { SafePlot as Plot } from '../../../components/charts/SafePlot';
import { seriesColor } from '../../../components/charts/plotTheme';
import { getPlotlyThemeTokens, usePlotlyThemeLayout } from '../../../components/charts/plotlyTheme';
import { readSemanticToken } from '../../../components/charts/semanticTokens';
import { Card, CardHeader, CardContent } from '../../../components/ui/Card';
import { Select } from '../../../components/ui/Select';
import { Badge } from '../../../components/ui/Badge';
import { NoRunEmptyState } from '../../../components/common/NoRunEmptyState';
import { Button } from '../../../components/ui/Button';
import { useCoarsePortrait } from '../../../hooks/useChartTheme';
import { useContainerWidth } from '../../../hooks/useContainerWidth';
import { CollapsiblePanel } from '../../dashboard/model-comparison/CollapsiblePanel';
import { useResultsStore } from '../../../store/resultsStore';
import { fetchApi } from '../../../api/client';
import { formatMetric } from '../../../utils/numberFormat';
import { formatMda, isMdaMetric } from '../../../utils/metricCalculations';
import { metricTitle } from '../../../utils/metricLabels';
import { getMetricDefinition } from '../../../data/metricsDefinitions';
import { activeTuningMetric, metricsWithRows } from './tuningMetricOptions';
import {
  Search, Trophy, BarChart3, Table2, Download, ArrowUpDown,
  ChevronUp, ChevronDown, Loader2, GitCompareArrows, Filter,
  Sparkles, TrendingUp, TrendingDown, Award, Layers,
  Settings2, Box, Cpu,
} from 'lucide-react';

// ============================================
// Types
// ============================================

interface TuneCombination {
  params: Record<string, unknown>;
  metric: string;
  mean: number;
  std?: number | null;
  n?: number | null;
  wflow_id?: string;
  model?: string;
  group?: string;
  engine?: string;
  /**
   * What kind of number `mean` is: 'tuning' is a resample estimate from the
   * tuning run; 'final_fit' scores the fitted model on the split in `split`.
   */
  source?: string | null;
  /** Data split behind a 'final_fit' score ('test' or 'train'). */
  split?: string | null;
}

/** Best and 1-SE parameters that one workflow's own tuner selected. */
interface TuneSelection {
  wflow_id?: string | null;
  best_params?: Record<string, unknown> | null;
  one_se_params?: Record<string, unknown> | null;
}

interface TuneLandscapeData {
  available: boolean;
  combinations: TuneCombination[];
  available_metrics: string[];
  best_params: Record<string, unknown> | null;
  one_se_params: Record<string, unknown> | null;
  /** Workflow best_params / one_se_params came from; null when not recorded. */
  best_wflow_id?: string | null;
  one_se_wflow_id?: string | null;
  /** One entry per tuned workflow; absent or empty on older results. */
  selections?: TuneSelection[];
}

/** Tuning rows the tuner selected, resolved once per landscape. */
interface SelectedCombos {
  /** Each workflow's best configuration. */
  best: ReadonlySet<TuneCombination>;
  /** Each workflow's 1-SE configuration (rows already in `best` excluded). */
  oneSe: ReadonlySet<TuneCombination>;
  /** The row behind the top-level one_se_params, for the 1-SE card. */
  primaryOneSe: TuneCombination | null;
}

/**
 * Scroll area of the Table view. It has a height limit, so a long table
 * scrolls inside it and the header stays in sight at its top.
 */
export const TUNE_TABLE_SCROLL_CLASS = 'max-h-[70vh] overflow-auto';
/** The header sticks to the top of that scroll area, never offset into it. */
export const TUNE_TABLE_HEAD_CLASS = 'sticky top-0 z-10 bg-[var(--bg-secondary)]';

/** A filter chip. Under the `sm` breakpoint it is a 44px touch target. */
export const TUNE_CHIP_CLASS =
  'inline-flex items-center justify-center px-2.5 py-1 max-sm:min-h-11 max-sm:px-3 rounded-full text-xs font-medium transition-colors border';
/** A model chip that is on: a neutral surface with the label in the text colour. */
export const TUNE_CHIP_ON_CLASS =
  'bg-[var(--surface-2)] text-[var(--text-primary)] border-[var(--border-strong)]';
/** A chip that is off: an outline at full text contrast, never faded out. */
export const TUNE_CHIP_OFF_CLASS =
  'bg-transparent text-[var(--text-primary)] border-dashed border-[var(--border-strong)] line-through decoration-[var(--text-muted)]';
/** The All / None links beside the chips; 44px square targets on a phone. */
export const TUNE_CHIP_LINK_CLASS =
  'inline-flex items-center justify-center text-xs transition-colors max-sm:min-h-11 max-sm:min-w-11';

type SortDirection = 'asc' | 'desc';
type ViewMode = 'chart' | 'parallel' | 'table';
type FacetBy = 'none' | 'workflow' | 'model' | 'group';
type FacetDimension = Exclude<FacetBy, 'none'>;
type ComboKind = 'tuning' | 'final_fit';

const FACET_DIMENSIONS: FacetDimension[] = ['workflow', 'model', 'group'];

const FACET_LABELS: Record<FacetDimension, string> = {
  workflow: 'Workflow',
  model: 'Model type',
  group: 'Group',
};

/** Level shown for rows that carry no value for the faceted dimension. */
const FACET_MISSING: Record<FacetDimension, string> = {
  workflow: 'not reported',
  model: 'not reported',
  group: 'all groups (pooled tuning)',
};

const MAX_FACET_PANELS = 12;

interface FacetPanel {
  key: string;
  /** Level and kind, e.g. "Workflow: wf_1 · tuning resamples". */
  label: string;
  /** Label plus the number of configurations the panel plots. */
  caption: string;
  yTitle?: string;
  combos: TuneCombination[];
  /** Rows with a numeric value for the plotted parameter. */
  plotted: number;
}

// ============================================
// Helper Functions
// ============================================

function formatParamValue(value: unknown): string {
  if (value === null || value === undefined) return '-';
  if (typeof value === 'number') {
    if (Number.isInteger(value)) return String(value);
    return value.toFixed(4);
  }
  return String(value);
}

// CD-7: delegate to the centralized formatter so Tuning figures match the rest
// of the dashboard and honour the global decimal-precision store.
// An MDA (a py_yardstick fraction here) goes through the dashboard's one MDA
// formatter; a standard deviation or a difference of MDAs reads as points.
function formatMetricValue(value: number, metric?: string): string {
  if (metric && isMdaMetric(metric)) return formatMda(value);
  return formatMetric(value, { grouping: false, metric: metric?.toLowerCase() });
}

// The backend's tune-landscape "metric" string (py_yardstick's own column
// label, e.g. combo.metric) sometimes diverges from the picker's metric id in
// metricsDefinitions.ts: the backend emits "r_squared" for what the picker
// calls "rsq", "adjusted_r_squared" for "rsq_adj", "f_meas" for "f1", and
// "bal_accuracy" for "balanced_accuracy" (see backend/services/metric_registry.py
// canonical_name vs. frontend id). Normalize before the direction lookup so
// these resolve correctly instead of silently falling through to the default.
const METRIC_ID_ALIASES: Record<string, string> = {
  r_squared: 'rsq',
  adjusted_r_squared: 'rsq_adj',
  f_meas: 'f1',
  bal_accuracy: 'balanced_accuracy',
};

/**
 * Whether a HIGHER mean is the better outcome for this metric. Every best/worst
 * ranking in this component must consult this instead of assuming ascending-mean
 * is best — that assumption inverts rankings for R², Adjusted R², R² Traditional,
 * MDA, and classification metrics like accuracy/precision/recall/F1/ROC-AUC.
 * Unknown metrics default to lower-is-better, matching the majority of metrics
 * in this system (RMSE, MAE, MAPE, ...).
 */
function isHigherBetterMetric(metricName: string | undefined): boolean {
  if (!metricName) return false;
  const id = METRIC_ID_ALIASES[metricName] ?? metricName;
  return getMetricDefinition(id)?.higherIsBetter ?? false;
}

/**
 * Whether a row carries a value for a parameter. A row from a workflow that
 * does not tune the parameter has none (older results store it as null); that
 * is missing, never zero.
 */
function hasParamValue(value: unknown): boolean {
  return value !== null && value !== undefined && value !== '';
}

/** The row's numeric value for `param`, or null when it has none. */
function numericParam(combo: TuneCombination, param: string): number | null {
  const raw = combo.params[param];
  if (!hasParamValue(raw)) return null;
  const x = Number(raw);
  return Number.isFinite(x) ? x : null;
}

/** Same parameter values, ignoring parameters either side does not have. */
function isParamsMatch(a: Record<string, unknown>, b: Record<string, unknown>): boolean {
  const keysA = Object.keys(a).filter((k) => hasParamValue(a[k]));
  const keysB = Object.keys(b).filter((k) => hasParamValue(b[k]));
  if (keysA.length !== keysB.length) return false;
  return keysA.every((k) => hasParamValue(b[k]) && String(a[k]) === String(b[k]));
}

/** Check if a combination is the same identity (params + workflow + model + group) */
function isComboMatch(a: TuneCombination, b: TuneCombination): boolean {
  if (a.wflow_id !== b.wflow_id) return false;
  if (a.model !== b.model) return false;
  if (a.group !== b.group) return false;
  return isParamsMatch(a.params, b.params);
}

/**
 * A parameter's share of the metric's variance, or null when it cannot be
 * estimated from the rows (see calculateParamImportance).
 */
interface ParamImportance {
  param: string;
  importance: number | null;
}

/**
 * Share of the metric's variance explained by each parameter (eta squared:
 * between-level sum of squares over total sum of squares), so it lies in [0, 1].
 *
 * Each parameter is scored on the rows that have a value for it: a workflow that
 * does not tune a parameter says nothing about it. When the rows include tuning
 * resample estimates, only those are used; final-fit scores are a different
 * kind of number and are not tuning evidence.
 *
 * When every value of a parameter occurs in a single row there is no spread
 * within a value to compare against: the between-value sum of squares equals
 * the total, so the share is 1 whatever the metric does. Such a parameter is
 * reported as not estimable (importance null) rather than as 100%.
 */
function calculateParamImportance(
  combinations: TuneCombination[],
  paramNames: string[]
): ParamImportance[] {
  if (combinations.length < 2) return [];

  const tuningRows = combinations.filter((c) => comboKind(c) === 'tuning');
  const evidence = tuningRows.length > 0 ? tuningRows : combinations;

  const importances = paramNames.map((param): ParamImportance => {
    const rows = evidence.filter((c) => hasParamValue(c.params[param]));
    if (rows.length < 2) return { param, importance: 0 };

    const levels = new Map<string, number[]>();
    for (const combo of rows) {
      const key = String(combo.params[param]);
      const values = levels.get(key);
      if (values) values.push(combo.mean);
      else levels.set(key, [combo.mean]);
    }
    // Only meaningful if there are at least 2 distinct values
    if (levels.size < 2) return { param, importance: 0 };
    // One row per value: no within-value spread, so the share is 1 by construction.
    if (levels.size === rows.length) return { param, importance: null };

    const mean = rows.reduce((s, c) => s + c.mean, 0) / rows.length;
    const totalSS = rows.reduce((s, c) => s + (c.mean - mean) ** 2, 0);
    if (totalSS === 0) return { param, importance: 0 };

    let betweenSS = 0;
    for (const values of levels.values()) {
      const levelMean = values.reduce((s, v) => s + v, 0) / values.length;
      betweenSS += values.length * (levelMean - mean) ** 2;
    }
    return { param, importance: Math.min(1, betweenSS / totalSS) };
  });

  // Estimated shares first, largest first; parameters that are not estimable last.
  return importances.sort((a, b) => (b.importance ?? -1) - (a.importance ?? -1));
}

/** The level of `dim` a combination belongs to, or null when it reports none. */
function facetLevel(c: TuneCombination, dim: FacetDimension): string | null {
  const value = dim === 'workflow' ? c.wflow_id : dim === 'model' ? c.model : c.group;
  return value ? value : null;
}

/** Tuning-resample rows and final-fit rows are different numbers; never pool them. */
function comboKind(c: TuneCombination): ComboKind {
  return c.source === 'final_fit' ? 'final_fit' : 'tuning';
}

/** Plain-language name for the kind of number a row holds, when the backend says. */
function kindQualifier(c: TuneCombination): string | null {
  if (c.source === 'final_fit') {
    return c.split ? `final fit, ${c.split} split` : 'final fit';
  }
  if (c.source === 'tuning') return 'tuning resamples';
  return null;
}

/**
 * Split combinations into facet panels keyed by (level, kind). Named levels are
 * sorted, the missing level goes last, and within one level the tuning panel
 * comes before the final-fit panel. A panel counts only the rows that have a
 * numeric value for `paramName`, since only those are plotted.
 */
function buildFacetPanels(
  combinations: TuneCombination[],
  dim: FacetDimension,
  paramName: string,
): FacetPanel[] {
  const byKey = new Map<string, { level: string | null; kind: ComboKind; combos: TuneCombination[] }>();
  for (const combo of combinations) {
    const level = facetLevel(combo, dim);
    const kind = comboKind(combo);
    const key = `${level ?? ''}\u0000${kind}`;
    let entry = byKey.get(key);
    if (!entry) {
      entry = { level, kind, combos: [] };
      byKey.set(key, entry);
    }
    entry.combos.push(combo);
  }

  const entries = [...byKey.values()].sort((a, b) => {
    if (a.level !== b.level) {
      if (a.level === null) return 1;
      if (b.level === null) return -1;
      return a.level.localeCompare(b.level);
    }
    if (a.kind === b.kind) return 0;
    return a.kind === 'tuning' ? -1 : 1;
  });

  return entries.map(({ level, kind, combos }) => {
    const qualifier = kindQualifier(combos[0]);
    const plotted = combos.filter((c) => numericParam(c, paramName) !== null).length;
    // One text run with explicit separators, so every level reads as a whole word.
    const label = [
      `${FACET_LABELS[dim]}: ${level ?? FACET_MISSING[dim]}`,
      ...(qualifier ? [qualifier] : []),
    ].join(' · ');
    return {
      key: `${level ?? '__missing__'}:${kind}`,
      label,
      caption: `${label} · ${configurationCount(plotted)}`,
      yTitle: qualifier ? `${metricTitle(combos[0].metric)} · ${qualifier}` : undefined,
      combos,
      plotted,
    };
  });
}

function configurationCount(n: number): string {
  return `${n} configuration${n === 1 ? '' : 's'}`;
}

/** A parameter set a tuner selected, and the workflow it belongs to (null: not recorded). */
interface SelectionTarget {
  wflowId: string | null;
  params: Record<string, unknown>;
}

/**
 * The tuning row a selection points at, or null.
 *
 * Only tuning rows qualify: a final-fit score is not a tuning candidate. A
 * selection that names its workflow matches that workflow's rows only. One that
 * does not (a single TuneResults, or results stored before workflows were
 * recorded) is matched across every tuning row. Either way the row is returned
 * only when exactly one row matches, so equal parameter values in two workflows
 * never mark both, or the wrong one.
 */
function resolveSelection(tuningRows: TuneCombination[], target: SelectionTarget): TuneCombination | null {
  const matches = tuningRows.filter(
    (c) =>
      (target.wflowId === null || c.wflow_id === target.wflowId) &&
      isParamsMatch(c.params, target.params),
  );
  return matches.length === 1 ? matches[0] : null;
}

/**
 * Resolve the Best and 1-SE rows of a landscape. Per-workflow selections are
 * used when the backend sends them; otherwise the top-level pair stands alone.
 */
function resolveSelectedCombos(landscape: TuneLandscapeData | null): SelectedCombos {
  const best = new Set<TuneCombination>();
  const oneSe = new Set<TuneCombination>();
  if (!landscape?.combinations?.length) return { best, oneSe, primaryOneSe: null };

  const tuningRows = landscape.combinations.filter((c) => comboKind(c) === 'tuning');
  const selections: TuneSelection[] = landscape.selections?.length
    ? landscape.selections
    : [
        {
          wflow_id: landscape.best_wflow_id ?? null,
          best_params: landscape.best_params,
          one_se_params: null,
        },
        {
          wflow_id: landscape.one_se_wflow_id ?? null,
          best_params: null,
          one_se_params: landscape.one_se_params,
        },
      ];

  for (const s of selections) {
    if (!s.best_params) continue;
    const row = resolveSelection(tuningRows, { wflowId: s.wflow_id ?? null, params: s.best_params });
    if (row) best.add(row);
  }
  for (const s of selections) {
    if (!s.one_se_params) continue;
    const row = resolveSelection(tuningRows, { wflowId: s.wflow_id ?? null, params: s.one_se_params });
    if (row && !best.has(row)) oneSe.add(row);
  }

  const primaryOneSe = landscape.one_se_params
    ? resolveSelection(tuningRows, {
        wflowId: landscape.one_se_wflow_id ?? null,
        params: landscape.one_se_params,
      })
    : null;

  return { best, oneSe, primaryOneSe };
}

// CD-1: stable distinct colours for models/workflows come from the shared,
// colour-blind-safe Okabe-Ito palette instead of a bespoke colour list.
function getColorForIndex(idx: number): string {
  return seriesColor(idx, true);
}

/** Marker colours of the tuning scatter, as concrete colour strings. */
interface ScatterMarkerColors {
  /** Ordinary configurations: neutral, so the selected rows stand out. */
  normal: string;
  /** Each workflow's best configuration (the success role of the Best badge). */
  best: string;
  /** Each workflow's 1-SE configuration (the info role of the 1-SE card). */
  oneSe: string;
  /** Halo around each marker, in the chart's paper colour, so overlaps stay apart. */
  outline: string;
}

/**
 * Read the scatter's marker colours off the active palette. Plotly cannot
 * resolve a CSS var(): it silently falls back to its colourway by trace index,
 * so the same legend entry would change colour from one panel to the next.
 */
function readScatterMarkerColors(): ScatterMarkerColors {
  return {
    normal: readSemanticToken('textMuted'),
    best: readSemanticToken('success'),
    oneSe: readSemanticToken('info'),
    outline: getPlotlyThemeTokens().paper,
  };
}

/**
 * Hyperparameters a workflow's tuner selected as best, or null when the
 * landscape does not record them for that workflow.
 */
function tunedBestParams(
  landscape: TuneLandscapeData | null,
  wflowId: string | undefined,
): Record<string, unknown> | null {
  if (!landscape || !wflowId) return null;
  const own = landscape.selections?.find((s) => s.wflow_id === wflowId);
  if (own) return own.best_params ?? null;
  return landscape.best_wflow_id === wflowId ? landscape.best_params : null;
}

// ============================================
// Component
// ============================================

export function TuningExplorer() {
  const activeResult = useResultsStore((s) => s.getActiveResult());

  const [landscapeState, setLandscapeState] = useState<{
    key: string;
    data: TuneLandscapeData | null;
    error: string | null;
  } | null>(null);
  const [selectedParam, setSelectedParam] = useState<string>('');
  const [sortColumn, setSortColumn] = useState<string>('mean');
  const [sortDirection, setSortDirection] = useState<SortDirection>('asc');
  const [viewMode, setViewMode] = useState<ViewMode>('chart');
  const coarsePortrait = useCoarsePortrait();
  // Filter chips. null is "no filter set": every chip is on and every row shown.
  const [selectedWorkflows, setSelectedWorkflows] = useState<ChipFilter>(null);
  const [selectedModels, setSelectedModels] = useState<ChipFilter>(null);
  const [selectedGroup, setSelectedGroup] = useState<string>('__all__');
  const [selectedMetric, setSelectedMetric] = useState<string>('');
  const [facetBy, setFacetBy] = useState<FacetBy>('none');

  // L3: fetch the tune-landscape for the active run. Only server-backed results
  // (a real jobId) have a queryable backend — imported results have no job to
  // fetch from, so they fall straight through to the empty state. `jobId` (with
  // the id fallback) is retained for the CSV export filename below.
  const jobId = activeResult?.jobId ?? activeResult?.id;
  const serverJobId = activeResult?.jobId;
  const landscapeReady = landscapeState?.key === serverJobId && Boolean(serverJobId);
  const landscape = landscapeReady ? landscapeState?.data ?? null : null;
  const error = landscapeReady ? landscapeState?.error ?? null : null;
  const loading = Boolean(serverJobId) && !landscapeReady;

  useEffect(() => {
    if (!serverJobId) return undefined;

    const controller = new AbortController();
    const key = serverJobId;
    fetchApi<TuneLandscapeData>(`/results/${key}/tune_landscape`, {
      signal: controller.signal,
    })
      .then((data) => {
        if (controller.signal.aborted) return;
        setLandscapeState({ key, data, error: null });
      })
      .catch((err) => {
        // A superseded request (tab switch / new active run) aborts — ignore it
        // so it never clobbers the newer request's state.
        if (
          controller.signal.aborted ||
          (err instanceof DOMException && err.name === 'AbortError')
        ) {
          return;
        }
        setLandscapeState({
          key,
          data: null,
          error: err instanceof Error ? err.message : 'Failed to load tuning results',
        });
      });

    return () => controller.abort();
  }, [serverJobId]);

  // Determine if we are in "config mode" (no tuning params) vs "tuning mode"
  const isConfigMode = useMemo(() => {
    if (!landscape?.combinations?.length) return false;
    return landscape.combinations.every(
      c => Object.keys(c.params).length === 0
    );
  }, [landscape]);

  if (isConfigMode && viewMode === 'parallel') {
    setViewMode('chart');
  }

  // Extract unique workflow IDs
  const workflowIds = useMemo(() => {
    if (!landscape?.combinations?.length) return [];
    const ids = new Set<string>();
    for (const combo of landscape.combinations) {
      if (combo.wflow_id) ids.add(combo.wflow_id);
    }
    return [...ids].sort();
  }, [landscape]);

  // Extract unique model names
  const modelNames = useMemo(() => {
    if (!landscape?.combinations?.length) return [];
    const names = new Set<string>();
    for (const combo of landscape.combinations) {
      if (combo.model) names.add(combo.model);
    }
    return [...names].sort();
  }, [landscape]);

  // Extract unique group names
  const groupNames = useMemo(() => {
    if (!landscape?.combinations?.length) return [];
    const names = new Set<string>();
    for (const combo of landscape.combinations) {
      if (combo.group) names.add(combo.group);
    }
    return [...names].sort();
  }, [landscape]);

  // Build model color map
  const modelColorMap = useMemo(() => {
    const map = new Map<string, string>();
    modelNames.forEach((name, idx) => map.set(name, getColorForIndex(idx)));
    return map;
  }, [modelNames]);

  const hasWorkflows = workflowIds.length > 0;
  const hasModels = modelNames.length > 0;
  const hasGroups = groupNames.length > 0;

  // The metrics that have rows, and the one shown: the user's choice, or the
  // tuned metric until they make one.
  const metricOptions = useMemo(
    () => metricsWithRows(landscape?.combinations ?? []),
    [landscape],
  );
  const activeMetric = activeTuningMetric(selectedMetric, metricOptions);

  // Filter combinations by selected workflows, models, and group
  const filteredCombinations = useMemo(() => {
    if (!landscape?.combinations) return [];
    let result = landscape.combinations;

    // Filter by group.
    // In tuning mode (has params): global tuning combos have no group — keep them visible
    // alongside the selected group's per-group combo so the full search landscape is shown.
    // In config mode (no params): strict filter to only the selected group.
    if (hasGroups && selectedGroup !== '__all__') {
      if (isConfigMode) {
        result = result.filter(c => c.group === selectedGroup);
      } else {
        // Keep global combos (group=null/undefined) AND combos for the selected group
        result = result.filter(c => !c.group || c.group === selectedGroup);
      }
    }

    // Filter by selected workflows
    if (hasWorkflows) {
      result = result.filter(c => passesChipFilter(selectedWorkflows, c.wflow_id));
    }

    // Filter by selected models
    if (hasModels) {
      result = result.filter(c => passesChipFilter(selectedModels, c.model));
    }

    // Filter by the shown metric (only applies when several metrics have rows)
    if (metricOptions.length > 1) {
      result = result.filter(c => c.metric === activeMetric);
    }

    return result;
  }, [landscape, selectedWorkflows, selectedModels, selectedGroup, metricOptions, activeMetric, hasWorkflows, hasModels, hasGroups, isConfigMode]);

  // Extract unique param names from combinations
  const paramNames = useMemo(() => {
    if (!filteredCombinations.length) return [];
    const allParams = new Set<string>();
    for (const combo of filteredCombinations) {
      Object.keys(combo.params).forEach((k) => allParams.add(k));
    }
    return [...allParams].sort();
  }, [filteredCombinations]);

  if (paramNames.length > 0 && (!selectedParam || !paramNames.includes(selectedParam))) {
    setSelectedParam(paramNames[0]);
  }

  // Facet dimensions worth offering: at least two levels among the shown rows.
  // Rows without a value share one level, so a run with no groups offers no
  // Group facet.
  const facetOptions = useMemo<FacetDimension[]>(() => {
    return FACET_DIMENSIONS.filter((dim) => {
      const levels = new Set(filteredCombinations.map((c) => facetLevel(c, dim)));
      return levels.size >= 2;
    });
  }, [filteredCombinations]);

  // A facet that the current filters no longer support falls back to none.
  const activeFacet: FacetBy = facetBy !== 'none' && facetOptions.includes(facetBy) ? facetBy : 'none';

  const facetPanels = useMemo<FacetPanel[]>(() => {
    if (activeFacet === 'none' || !selectedParam) return [];
    return buildFacetPanels(filteredCombinations, activeFacet, selectedParam);
  }, [filteredCombinations, activeFacet, selectedParam]);
  // A level whose rows have no value for the plotted parameter (a workflow that
  // does not tune it) gets no panel; a note under the grid names it instead.
  const drawnFacetPanels = facetPanels.filter((p) => p.plotted > 0);
  const emptyFacetPanels = facetPanels.filter((p) => p.plotted === 0);

  // Best / 1-SE rows, each scoped to the workflow its tuner selected it for.
  const selectedCombos = useMemo(() => resolveSelectedCombos(landscape), [landscape]);

  // Group facet: a workflow whose rows for the plotted parameter are all pooled
  // tuning rows has no per-group panel. The note under the grid names it.
  const workflowsWithoutGroupRows = useMemo(() => {
    if (activeFacet !== 'group' || !selectedParam) return [];
    const plotted = filteredCombinations.filter(
      (c) => c.wflow_id && numericParam(c, selectedParam) !== null,
    );
    const grouped = new Set(plotted.filter((c) => c.group).map((c) => c.wflow_id));
    return [...new Set(plotted.map((c) => c.wflow_id as string))]
      .filter((w) => !grouped.has(w))
      .sort();
  }, [activeFacet, selectedParam, filteredCombinations]);

  // A final-fit panel plots the value each fitted model used. Where that is not
  // the value the workflow's tuner selected, the note under the grid says so.
  const finalFitParamGaps = useMemo(() => {
    if (activeFacet === 'none' || !selectedParam) return [];
    const byWorkflow = new Map<string, { used: Set<string>; tuned: string }>();
    for (const c of filteredCombinations) {
      if (comboKind(c) !== 'final_fit' || !c.wflow_id) continue;
      const used = numericParam(c, selectedParam);
      const tuned = tunedBestParams(landscape, c.wflow_id)?.[selectedParam];
      if (used === null || !hasParamValue(tuned) || Number(tuned) === used) continue;
      let entry = byWorkflow.get(c.wflow_id);
      if (!entry) {
        entry = { used: new Set(), tuned: formatParamValue(tuned) };
        byWorkflow.set(c.wflow_id, entry);
      }
      entry.used.add(formatParamValue(used));
    }
    return [...byWorkflow.entries()]
      .sort(([a], [b]) => a.localeCompare(b))
      .map(([wflowId, { used, tuned }]) => ({ wflowId, used: [...used].join(', '), tuned }));
  }, [activeFacet, selectedParam, filteredCombinations, landscape]);

  // Sort combinations for table
  const sortedCombinations = useMemo(() => {
    if (!filteredCombinations.length) return [];
    const sorted = [...filteredCombinations];

    sorted.sort((a, b) => {
      let valA: number | string;
      let valB: number | string;

      if (sortColumn === 'mean') {
        valA = a.mean;
        valB = b.mean;
      } else if (sortColumn === 'std') {
        valA = a.std ?? Infinity;
        valB = b.std ?? Infinity;
      } else if (sortColumn === 'wflow_id') {
        valA = a.wflow_id ?? '';
        valB = b.wflow_id ?? '';
        return sortDirection === 'asc'
          ? (valA as string).localeCompare(valB as string)
          : (valB as string).localeCompare(valA as string);
      } else if (sortColumn === 'model') {
        valA = a.model ?? '';
        valB = b.model ?? '';
        return sortDirection === 'asc'
          ? (valA as string).localeCompare(valB as string)
          : (valB as string).localeCompare(valA as string);
      } else if (sortColumn === 'group') {
        valA = a.group ?? '';
        valB = b.group ?? '';
        return sortDirection === 'asc'
          ? (valA as string).localeCompare(valB as string)
          : (valB as string).localeCompare(valA as string);
      } else if (sortColumn === 'engine') {
        valA = a.engine ?? '';
        valB = b.engine ?? '';
        return sortDirection === 'asc'
          ? (valA as string).localeCompare(valB as string)
          : (valB as string).localeCompare(valA as string);
      } else {
        // Sort by param value
        valA = Number(a.params[sortColumn]) || 0;
        valB = Number(b.params[sortColumn]) || 0;
      }

      if (typeof valA === 'number' && typeof valB === 'number') {
        return sortDirection === 'asc' ? valA - valB : valB - valA;
      }
      return 0;
    });

    return sorted;
  }, [filteredCombinations, sortColumn, sortDirection]);

  // Direction of the active tuning metric — every best/worst ranking below must
  // consult this instead of assuming a lower mean always wins (R², Adjusted R²,
  // R² Traditional, and MDA are all higher-is-better).
  const higherIsBetter = useMemo(
    () => isHigherBetterMetric(activeMetric || undefined),
    [activeMetric]
  );

  // What each tuned workflow selected, for the shown metric.
  const selectionRows = useMemo(
    () => workflowSelections(landscape, metricOptions.length > 1 ? activeMetric : ''),
    [landscape, metricOptions, activeMetric],
  );
  // The workflows the filters leave on screen. The summary cards describe these.
  const workflowsShown = useMemo(() => shownWorkflows(filteredCombinations), [filteredCombinations]);

  // Best and worst of the rows the filters show: the Best Configuration card,
  // the chart and the table all describe the same rows.
  const bestCombo = useMemo(() => {
    if (!sortedCombinations.length) return null;
    return sortedCombinations.reduce((best, curr) =>
      (higherIsBetter ? curr.mean > best.mean : curr.mean < best.mean) ? curr : best
    );
  }, [sortedCombinations, higherIsBetter]);

  const worstCombo = useMemo(() => {
    if (!sortedCombinations.length) return null;
    return sortedCombinations.reduce((worst, curr) =>
      (higherIsBetter ? curr.mean < worst.mean : curr.mean > worst.mean) ? curr : worst
    );
  }, [sortedCombinations, higherIsBetter]);

  // 1-SE rule combination of the workflow the Best Configuration card shows,
  // when the current filters still show it. Results that record no workflow
  // keep the single top-level 1-SE pick.
  const oneSeCombo = useMemo(() => {
    const own = bestCombo?.wflow_id
      ? selectionRows.find((s) => s.wflowId === bestCombo.wflow_id)
      : undefined;
    const row = own ? own.oneSe : selectedCombos.primaryOneSe;
    if (!row || !filteredCombinations.includes(row)) return null;
    if (bestCombo?.wflow_id && row.wflow_id && row.wflow_id !== bestCombo.wflow_id) return null;
    return row;
  }, [selectedCombos, selectionRows, bestCombo, filteredCombinations]);

  // Top 5 and bottom 5 (byMetric is sorted best-first, direction-aware)
  const { top5, bottom5 } = useMemo(() => {
    if (sortedCombinations.length < 2) return { top5: [], bottom5: [] };
    const byMetric = [...sortedCombinations].sort((a, b) =>
      higherIsBetter ? b.mean - a.mean : a.mean - b.mean
    );
    return {
      top5: byMetric.slice(0, Math.min(5, byMetric.length)),
      bottom5: byMetric.slice(-Math.min(5, byMetric.length)).reverse(),
    };
  }, [sortedCombinations, higherIsBetter]);

  // Differing params between top 5 and bottom 5
  const differingParams = useMemo(() => {
    if (!top5.length || !bottom5.length) return new Set<string>();
    const diffs = new Set<string>();
    for (const param of paramNames) {
      const topVals = new Set(top5.map(c => String(c.params[param] ?? 'null')));
      const bottomVals = new Set(bottom5.map(c => String(c.params[param] ?? 'null')));
      const overlap = [...topVals].filter(v => bottomVals.has(v));
      if (overlap.length < Math.max(topVals.size, bottomVals.size)) {
        diffs.add(param);
      }
    }
    return diffs;
  }, [top5, bottom5, paramNames]);

  // Parameter importance
  const paramImportance = useMemo(() => {
    return calculateParamImportance(filteredCombinations, paramNames);
  }, [filteredCombinations, paramNames]);

  const handleSort = useCallback((column: string) => {
    if (sortColumn === column) {
      setSortDirection((d) => (d === 'asc' ? 'desc' : 'asc'));
    } else {
      setSortColumn(column);
      setSortDirection('asc');
    }
  }, [sortColumn]);

  // Toggle workflow filter
  const toggleWorkflow = useCallback((wfId: string) => {
    setSelectedWorkflows(prev => toggleChip(prev, wfId, workflowIds));
  }, [workflowIds]);

  const selectAllWorkflows = useCallback(() => {
    setSelectedWorkflows(null);
  }, []);

  // "Show only" on a Selected configuration row: that workflow alone, with
  // the model-type chips reset so they cannot hide it.
  const showOnlyWorkflow = useCallback((wfId: string) => {
    setSelectedWorkflows(new Set([wfId]));
    setSelectedModels(null);
  }, []);

  const clearAllWorkflows = useCallback(() => {
    setSelectedWorkflows(new Set<string>());
  }, []);

  // Toggle model filter
  const toggleModel = useCallback((model: string) => {
    setSelectedModels(prev => toggleChip(prev, model, modelNames));
  }, [modelNames]);

  const selectAllModels = useCallback(() => {
    setSelectedModels(null);
  }, []);

  const clearAllModels = useCallback(() => {
    setSelectedModels(new Set<string>());
  }, []);

  // Clear all filters — reset to showing all combinations
  const clearAllFilters = useCallback(() => {
    setSelectedGroup('__all__');
    setSelectedWorkflows(null);
    setSelectedModels(null);
  }, []);

  // Export to CSV
  const handleExport = useCallback(() => {
    if (!sortedCombinations.length) return;
    const headers = [
      ...(hasModels ? ['model'] : []),
      ...(hasWorkflows ? ['workflow'] : []),
      ...(hasGroups ? ['group'] : []),
      ...paramNames,
      'engine',
      'metric',
      'mean',
      'std',
      'n',
    ];
    const rows = sortedCombinations.map((combo) => [
      ...(hasModels ? [combo.model ?? ''] : []),
      ...(hasWorkflows ? [combo.wflow_id ?? ''] : []),
      ...(hasGroups ? [combo.group ?? ''] : []),
      ...paramNames.map((p) => formatParamValue(combo.params[p])),
      combo.engine ?? '',
      combo.metric,
      formatMetricValue(combo.mean),
      combo.std != null ? formatMetricValue(combo.std) : '',
      combo.n != null ? String(combo.n) : '',
    ]);

    const csv = [headers.join(','), ...rows.map((r) => r.join(','))].join('\n');
    const blob = new Blob([csv], { type: 'text/csv' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `tuning_results_${jobId || 'unknown'}.csv`;
    a.click();
    URL.revokeObjectURL(url);
  }, [sortedCombinations, paramNames, jobId, hasWorkflows, hasModels, hasGroups]);

  const canShowParallel = paramNames.length >= 2 && !isConfigMode;

  // ============================================
  // Render
  // ============================================

  if (loading) {
    return (
      <Card>
        <CardContent>
          <div className="flex items-center justify-center py-12 text-[var(--text-secondary)]">
            <Loader2 className="w-5 h-5 mr-2 animate-spin" />
            Loading tuning results...
          </div>
        </CardContent>
      </Card>
    );
  }

  if (error) {
    return (
      <Card>
        <CardContent>
          <div className="text-center py-8 text-[var(--text-secondary)]">
            <p>Could not load tuning results: {error}</p>
          </div>
        </CardContent>
      </Card>
    );
  }

  if (!activeResult) {
    return (
      <NoRunEmptyState
        shows="This tab shows the hyperparameter search of a tuned run: every configuration tried and the one selected."
        icon={Search}
      />
    );
  }

  if (!landscape || !landscape.available || landscape.combinations.length === 0) {
    return (
      <Card>
        <CardContent>
          <div className="text-center py-8 text-[var(--text-secondary)]">
            <Search className="w-8 h-8 mx-auto mb-3 opacity-40" />
            <p className="font-medium">No Tuning Results Available</p>
            <p className="text-sm mt-1 text-[var(--text-muted)]">
              Run a workflow with hyperparameter tuning enabled (grid search, Bayesian, etc.) to see tuning results here.
            </p>
          </div>
        </CardContent>
      </Card>
    );
  }

  const metricName = activeMetric || 'metric';
  const metricRange = bestCombo && worstCombo
    ? Math.abs(worstCombo.mean - bestCombo.mean)
    : 0;

  // The same trial table backs the Table view and the coarse-portrait "Trials" panel (H-P1-59).
  const configTableEl = (
    <ConfigTable
      combinations={sortedCombinations}
      paramNames={paramNames}
      metricName={metricName}
      hasWorkflows={hasWorkflows}
      hasModels={hasModels}
      hasGroups={hasGroups}
      isConfigMode={isConfigMode}
      bestCombo={bestCombo}
      oneSeCombo={oneSeCombo}
      modelColorMap={modelColorMap}
      sortColumn={sortColumn}
      sortDirection={sortDirection}
      onSort={handleSort}
    />
  );

  return (
    <div className="space-y-4">
      {/* Header with controls */}
      <Card>
        <CardHeader>
          <div className="ipad-portrait-stack flex w-full flex-wrap items-center justify-between gap-2">
            <div className="ipad-portrait-full flex items-center gap-2">
              {isConfigMode ? (
                <Settings2 className="w-5 h-5 text-[var(--accent-text)]" />
              ) : (
                <BarChart3 className="w-5 h-5 text-[var(--accent-text)]" />
              )}
              <h3 className="text-lg font-semibold text-[var(--text-primary)]">
                {isConfigMode ? 'Model Configurations & Performance' : 'Hyperparameter Tuning Results'}
              </h3>
              <Badge variant="default" size="sm">
                {landscape.combinations.length} {isConfigMode ? 'models' : 'configurations'}
              </Badge>
              {filteredCombinations.length < landscape.combinations.length && (
                <Badge variant="outline" size="sm">
                  {filteredCombinations.length} shown
                </Badge>
              )}
            </div>
            <div className="ipad-portrait-full flex flex-wrap items-center gap-2">
              {/* View toggle */}
              <div role="group" aria-label="Results view" className="flex border border-[var(--border-secondary)] rounded-md overflow-hidden">
                <button
                  onClick={() => setViewMode('chart')}
                  aria-pressed={viewMode === 'chart'}
                  className={`shell-hit max-sm:min-h-11 px-3 py-1.5 text-xs font-medium transition-colors ${
                    viewMode === 'chart'
                      ? 'bg-[var(--primary)] text-[var(--on-primary)]'
                      : 'bg-[var(--bg-secondary)] text-[var(--text-secondary)] hover:bg-[var(--bg-tertiary)]'
                  }`}
                >
                  <BarChart3 className="w-3.5 h-3.5 inline mr-1" />
                  Chart
                </button>
                {canShowParallel && (
                  <button
                    onClick={() => setViewMode('parallel')}
                    aria-pressed={viewMode === 'parallel'}
                    className={`shell-hit max-sm:min-h-11 px-3 py-1.5 text-xs font-medium transition-colors ${
                      viewMode === 'parallel'
                        ? 'bg-[var(--primary)] text-[var(--on-primary)]'
                        : 'bg-[var(--bg-secondary)] text-[var(--text-secondary)] hover:bg-[var(--bg-tertiary)]'
                    }`}
                  >
                    <Layers className="w-3.5 h-3.5 inline mr-1" />
                    Parallel
                  </button>
                )}
                <button
                  onClick={() => setViewMode('table')}
                  aria-pressed={viewMode === 'table'}
                  className={`shell-hit max-sm:min-h-11 px-3 py-1.5 text-xs font-medium transition-colors ${
                    viewMode === 'table'
                      ? 'bg-[var(--primary)] text-[var(--on-primary)]'
                      : 'bg-[var(--bg-secondary)] text-[var(--text-secondary)] hover:bg-[var(--bg-tertiary)]'
                  }`}
                >
                  <Table2 className="w-3.5 h-3.5 inline mr-1" />
                  Table
                </button>
              </div>
              <Button variant="outline" size="sm" onClick={handleExport} leftIcon={<Download className="w-3.5 h-3.5" />}>
                CSV
              </Button>
            </div>
          </div>
        </CardHeader>

        {/* Metric selector - only shown when more than one metric has rows */}
        {metricOptions.length > 1 && (
          <CardContent className="border-b border-[var(--border-primary)]">
            <div className="flex items-center gap-3">
              <div className="flex items-center gap-1.5 text-sm text-[var(--text-secondary)]">
                <BarChart3 className="w-3.5 h-3.5" />
                <span className="font-medium">Metric:</span>
              </div>
              <div className="w-48">
                <Select
                  aria-label="Metric to display"
                  value={activeMetric}
                  onChange={(value) => setSelectedMetric(value)}
                  options={metricOptions.map((m) => ({ value: m, label: metricTitle(m) }))}
                />
              </div>
            </div>
          </CardContent>
        )}

        {/* Group filter dropdown (shown when groups are present) */}
        {hasGroups && (
          <CardContent className="border-b border-[var(--border-primary)]">
            <div className="flex items-center gap-3">
              <div className="flex items-center gap-1.5 text-sm text-[var(--text-secondary)]">
                <Box className="w-3.5 h-3.5" />
                <span className="font-medium">Group:</span>
              </div>
              <div className="w-48">
                <Select
                  aria-label="Filter by group"
                  value={selectedGroup}
                  onChange={(value) => setSelectedGroup(value)}
                  options={[
                    { value: '__all__', label: `All groups (${groupNames.length})` },
                    ...groupNames.map(g => ({ value: g, label: g })),
                  ]}
                />
              </div>
            </div>
          </CardContent>
        )}

        {/* Model filter badges (shown when model names are present) */}
        {hasModels && (
          <CardContent className="border-b border-[var(--border-primary)]">
            <div className="flex items-center gap-3 flex-wrap">
              <div className="flex items-center gap-1.5 text-sm text-[var(--text-secondary)]">
                <Cpu className="w-3.5 h-3.5" />
                <span className="font-medium">Models:</span>
              </div>
              <div
                role="group"
                aria-label={`Model types shown: ${chipsOnCount(selectedModels, modelNames)} of ${modelNames.length}`}
                className="flex items-center gap-1.5 flex-wrap"
              >
                {modelNames.map((model) => {
                  const color = modelColorMap.get(model) || '#64748b';
                  const isSelected = chipIsOn(selectedModels, model);
                  return (
                    <button
                      key={model}
                      type="button"
                      onClick={() => toggleModel(model)}
                      aria-pressed={isSelected}
                      data-testid="tuning-model-chip"
                      className={`${TUNE_CHIP_CLASS} ${isSelected ? TUNE_CHIP_ON_CLASS : TUNE_CHIP_OFF_CLASS}`}
                    >
                      {/* The series colour marks the chip; the label stays in the text colour. */}
                      <span
                        aria-hidden="true"
                        data-testid="tuning-model-chip-swatch"
                        className="mr-1.5 inline-block h-2.5 w-2.5 flex-shrink-0 rounded-full"
                        style={{ backgroundColor: color }}
                      />
                      {model}
                    </button>
                  );
                })}
              </div>
              <div className="flex items-center gap-1 ml-auto">
                <button
                  type="button"
                  onClick={selectAllModels}
                  aria-label="Show all model types"
                  className={`${TUNE_CHIP_LINK_CLASS} text-[var(--accent-text)] hover:text-[var(--primary-hover)]`}
                >
                  All
                </button>
                <span className="text-[var(--text-muted)]" aria-hidden="true">/</span>
                <button
                  type="button"
                  onClick={clearAllModels}
                  aria-label="Hide all model types"
                  className={`${TUNE_CHIP_LINK_CLASS} text-[var(--text-secondary)] hover:text-[var(--text-primary)]`}
                >
                  None
                </button>
              </div>
            </div>
          </CardContent>
        )}

        {/* Workflow filter (shown when wflow_id is present) */}
        {hasWorkflows && (
          <CardContent className="border-b border-[var(--border-primary)]">
            <div className="flex items-center gap-3 flex-wrap">
              <div className="flex items-center gap-1.5 text-sm text-[var(--text-secondary)]">
                <Filter className="w-3.5 h-3.5" />
                <span className="font-medium">Workflows:</span>
              </div>
              <div
                role="group"
                aria-label={`Workflows shown: ${chipsOnCount(selectedWorkflows, workflowIds)} of ${workflowIds.length}`}
                className="flex items-center gap-1.5 flex-wrap"
              >
                {workflowIds.map((wfId) => {
                  const isSelected = chipIsOn(selectedWorkflows, wfId);
                  return (
                    <button
                      key={wfId}
                      type="button"
                      onClick={() => toggleWorkflow(wfId)}
                      aria-pressed={isSelected}
                      data-testid="tuning-workflow-chip"
                      className={`${TUNE_CHIP_CLASS} ${
                        isSelected
                          ? 'bg-[color-mix(in_srgb,var(--accent-text)_20%,transparent)] text-[var(--accent-text)] border-[color-mix(in_srgb,var(--accent-text)_30%,transparent)]'
                          : TUNE_CHIP_OFF_CLASS
                      }`}
                    >
                      {wfId}
                    </button>
                  );
                })}
              </div>
              <div className="flex items-center gap-1 ml-auto">
                <button
                  type="button"
                  onClick={selectAllWorkflows}
                  aria-label="Show all workflows"
                  className={`${TUNE_CHIP_LINK_CLASS} text-[var(--accent-text)] hover:text-[var(--primary-hover)]`}
                >
                  All
                </button>
                <span className="text-[var(--text-muted)]" aria-hidden="true">/</span>
                <button
                  type="button"
                  onClick={clearAllWorkflows}
                  aria-label="Hide all workflows"
                  className={`${TUNE_CHIP_LINK_CLASS} text-[var(--text-secondary)] hover:text-[var(--text-primary)]`}
                >
                  None
                </button>
              </div>
            </div>
          </CardContent>
        )}

        {/* Clear Filters button — only shown when any filter is active */}
        {filteredCombinations.length < landscape.combinations.length && (
          <CardContent>
            <div className="flex items-center justify-end">
              <Button
                variant="outline"
                size="sm"
                onClick={clearAllFilters}
                leftIcon={<Filter className="w-3.5 h-3.5" />}
              >
                Clear Filters ({filteredCombinations.length} of {landscape.combinations.length} shown)
              </Button>
            </div>
          </CardContent>
        )}
      </Card>

      {filteredCombinations.length === 0 ? (
        <Card>
          <CardContent>
            <p className="py-6 text-center text-sm text-[var(--text-secondary)]" data-testid="tuning-nothing-shown">
              No configuration matches the filters. Turn a model or workflow chip back on, or
              clear the filters.
            </p>
          </CardContent>
        </Card>
      ) : (
      <>
      {/* What each tuned workflow selected */}
      {!isConfigMode && selectionRows.length > 0 && (
        <SelectedConfigurations
          rows={selectionRows}
          metricName={metricName}
          workflowsShown={workflowsShown}
          canFilter={hasWorkflows && workflowIds.length > 1}
          onShowOnly={showOnlyWorkflow}
          onShowAll={clearAllFilters}
        />
      )}

      {/* Best configuration card: the best of the rows the filters show */}
      {bestCombo && (
        <Card>
          <CardContent>
            <div className="flex items-start gap-3">
              <div className="p-2 rounded-lg bg-[color-mix(in_srgb,var(--accent-text)_10%,transparent)] flex-shrink-0">
                <Trophy className="w-5 h-5 text-[var(--accent-text)]" />
              </div>
              <div className="min-w-0 flex-1">
                <div className="flex items-center gap-2 flex-wrap">
                  <span className="text-sm font-medium text-[var(--text-primary)]">
                    Best Configuration
                  </span>
                  <Badge variant="success" size="sm">
                    {filteredCombinations.length < landscape.combinations.length
                      ? `Best of ${filteredCombinations.length} shown`
                      : `Best of ${landscape.combinations.length}`}
                  </Badge>
                  {metricRange > 0 && (
                    <span className="text-xs text-[var(--text-muted)]">
                      Range: {formatMetricValue(metricRange, metricName)}
                    </span>
                  )}
                </div>
                {/* Model and workflow info */}
                <div className="flex items-center gap-2 mt-1 flex-wrap">
                  {bestCombo.model && (
                    <Badge
                      variant="default"
                      size="sm"
                      style={{
                        backgroundColor: `${modelColorMap.get(bestCombo.model) || '#64748b'}15`,
                        color: modelColorMap.get(bestCombo.model) || '#64748b',
                        borderColor: `${modelColorMap.get(bestCombo.model) || '#64748b'}30`,
                      }}
                      className="border"
                    >
                      {bestCombo.model}
                    </Badge>
                  )}
                  {bestCombo.engine && (
                    <EngineBadge engine={bestCombo.engine} />
                  )}
                  {bestCombo.group && (
                    <Badge variant="outline" size="sm">
                      {bestCombo.group}
                    </Badge>
                  )}
                </div>
                <div className="text-xs text-[var(--text-secondary)] mt-1">
                  {metricTitle(metricName)} = <span className="font-mono font-semibold text-[var(--accent-text)]">{formatMetricValue(bestCombo.mean, metricName)}</span>
                  {bestCombo.std != null && (
                    <span className="text-[var(--text-muted)]"> (std: {formatMetricValue(bestCombo.std, metricName)})</span>
                  )}
                  {hasWorkflows && bestCombo.wflow_id && (
                    <span className="text-[var(--text-muted)]"> | {bestCombo.wflow_id}</span>
                  )}
                </div>
                {/* Show params only if there are any */}
                {Object.keys(bestCombo.params).length > 0 && (
                  <div className="mt-2 flex flex-wrap gap-2">
                    {Object.entries(bestCombo.params).map(([key, val]) => (
                      <span
                        key={key}
                        className="inline-flex items-center px-2 py-1 rounded-md text-xs font-mono bg-[var(--bg-tertiary)] text-[var(--text-primary)]"
                      >
                        <span className="text-[var(--text-muted)] mr-1">{key}:</span>
                        {formatParamValue(val)}
                      </span>
                    ))}
                  </div>
                )}
              </div>
            </div>
          </CardContent>
        </Card>
      )}

      {/* 1-SE Rule configuration card */}
      {oneSeCombo && bestCombo && !isComboMatch(oneSeCombo, bestCombo) && (
        <Card>
          <CardContent>
            <div className="flex items-start gap-3">
              <div className="p-2 rounded-lg bg-[color-mix(in_srgb,var(--info)_10%,transparent)] flex-shrink-0">
                <Award className="w-5 h-5 text-[var(--info)]" />
              </div>
              <div className="min-w-0 flex-1">
                <div className="flex items-center gap-2 flex-wrap">
                  <span className="text-sm font-medium text-[var(--text-primary)]">
                    1-SE Rule Configuration
                  </span>
                  <Badge variant="info" size="sm">
                    Simpler model
                  </Badge>
                </div>
                {/* Model and workflow info */}
                <div className="flex items-center gap-2 mt-1 flex-wrap">
                  {oneSeCombo.model && (
                    <Badge
                      variant="default"
                      size="sm"
                      style={{
                        backgroundColor: `${modelColorMap.get(oneSeCombo.model) || '#64748b'}15`,
                        color: modelColorMap.get(oneSeCombo.model) || '#64748b',
                        borderColor: `${modelColorMap.get(oneSeCombo.model) || '#64748b'}30`,
                      }}
                      className="border"
                    >
                      {oneSeCombo.model}
                    </Badge>
                  )}
                  {oneSeCombo.engine && (
                    <EngineBadge engine={oneSeCombo.engine} />
                  )}
                </div>
                <div className="text-xs text-[var(--text-secondary)] mt-1">
                  {metricTitle(metricName)} = <span className="font-mono font-semibold text-[var(--info-text)]">{formatMetricValue(oneSeCombo.mean, metricName)}</span>
                  {oneSeCombo.std != null && (
                    <span className="text-[var(--text-muted)]"> (std: {formatMetricValue(oneSeCombo.std, metricName)})</span>
                  )}
                  {hasWorkflows && oneSeCombo.wflow_id && (
                    <span className="text-[var(--text-muted)]"> | {oneSeCombo.wflow_id}</span>
                  )}
                  <span className="text-[var(--text-muted)]">
                    {' '}| Within 1 SE of best ({formatMetricValue(Math.abs(oneSeCombo.mean - bestCombo.mean), metricName)} diff)
                  </span>
                </div>
                {Object.keys(oneSeCombo.params).length > 0 && (
                  <div className="mt-2 flex flex-wrap gap-2">
                    {Object.entries(oneSeCombo.params).map(([key, val]) => {
                      const isDifferent = String(val) !== String(bestCombo.params[key]);
                      return (
                        <span
                          key={key}
                          className={`inline-flex items-center px-2 py-1 rounded-md text-xs font-mono ${
                            isDifferent
                              ? 'bg-[color-mix(in_srgb,var(--info)_10%,transparent)] text-[var(--info-text)] border border-[color-mix(in_srgb,var(--info)_20%,transparent)]'
                              : 'bg-[var(--bg-tertiary)] text-[var(--text-primary)]'
                          }`}
                        >
                          <span className="text-[var(--text-muted)] mr-1">{key}:</span>
                          {formatParamValue(val)}
                        </span>
                      );
                    })}
                  </div>
                )}
              </div>
            </div>
          </CardContent>
        </Card>
      )}

      {/* Chart view - tuning mode: scatter plot; config mode: grouped bar chart */}
      {viewMode === 'chart' && (
        <Card>
          {/* Only show parameter selector in tuning mode */}
          {!isConfigMode && paramNames.length > 0 && (
            <CardHeader>
              <div className="flex flex-wrap items-center gap-3">
                <span className="text-sm font-medium text-[var(--text-secondary)]">Parameter:</span>
                <div className="w-48">
                  <Select
                    aria-label="Parameter to plot"
                    value={selectedParam}
                    onChange={(value) => setSelectedParam(value)}
                    options={paramNames.map((p) => ({ value: p, label: p }))}
                  />
                </div>
                {facetOptions.length > 0 && (
                  <>
                    <span className="text-sm font-medium text-[var(--text-secondary)]">Facet by:</span>
                    <div className="w-48">
                      <Select
                        aria-label="Facet by"
                        value={activeFacet}
                        onChange={(value) => setFacetBy(value as FacetBy)}
                        options={[
                          { value: 'none', label: 'None' },
                          ...facetOptions.map((dim) => ({ value: dim, label: FACET_LABELS[dim] })),
                        ]}
                      />
                    </div>
                  </>
                )}
              </div>
            </CardHeader>
          )}
          <CardContent className="ipad-landscape-bleed">
            {isConfigMode ? (
              <ModelComparisonBarChart
                combinations={filteredCombinations}
                metricName={metricName}
                modelColorMap={modelColorMap}
              />
            ) : selectedParam && activeFacet !== 'none' ? (
              <div>
                {drawnFacetPanels.length > 0 ? (
                  <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
                    {drawnFacetPanels.slice(0, MAX_FACET_PANELS).map((panel) => (
                      <figure
                        key={panel.key}
                        className="m-0 min-w-0 rounded-md border border-[var(--border-secondary)] p-2"
                      >
                        <figcaption className="mb-1 text-sm font-medium text-[var(--text-secondary)]">
                          {panel.caption}
                        </figcaption>
                        <TuningScatterPlot
                          panel
                          yTitle={panel.yTitle}
                          combinations={panel.combos}
                          paramName={selectedParam}
                          metricName={metricName}
                          bestCombos={selectedCombos.best}
                          oneSeCombos={selectedCombos.oneSe}
                          hasWorkflows={hasWorkflows}
                        />
                      </figure>
                    ))}
                  </div>
                ) : (
                  <div className="text-center py-8 text-[var(--text-muted)] text-sm">
                    No numeric values found for parameter &quot;{selectedParam}&quot;
                  </div>
                )}
                <p className="mt-3 text-xs text-[var(--text-muted)]">
                  Each panel uses its own axis scales.
                </p>
                {emptyFacetPanels.length > 0 && (
                  <p className="mt-1 text-xs text-[var(--text-muted)]">
                    No {selectedParam} values, so not shown:{' '}
                    {emptyFacetPanels
                      .map((p) => `${p.label} (${configurationCount(p.combos.length)})`)
                      .join('; ')}
                    .
                  </p>
                )}
                {workflowsWithoutGroupRows.length > 0 && (
                  <p className="mt-1 text-xs text-[var(--text-muted)]">
                    No per-group {selectedParam} values, so only in the pooled tuning panel:{' '}
                    {workflowsWithoutGroupRows.join(', ')}.
                  </p>
                )}
                {finalFitParamGaps.length > 0 && (
                  <p className="mt-1 text-xs text-[var(--text-muted)]">
                    Final-fit panels plot the {selectedParam} each fitted model used, not the tuned value:{' '}
                    {finalFitParamGaps
                      .map((g) => `${g.wflowId} final fits used ${g.used}; its tuner selected ${g.tuned}`)
                      .join('. ')}
                    .
                  </p>
                )}
                {drawnFacetPanels.length > MAX_FACET_PANELS && (
                  <p className="mt-1 text-xs text-[var(--text-muted)]">
                    Showing the first {MAX_FACET_PANELS} of {drawnFacetPanels.length} panels. Narrow the
                    Group, Model or Workflow filters to see the rest.
                  </p>
                )}
              </div>
            ) : selectedParam ? (
              <TuningScatterPlot
                combinations={filteredCombinations}
                paramName={selectedParam}
                metricName={metricName}
                bestCombos={selectedCombos.best}
                oneSeCombos={selectedCombos.oneSe}
                hasWorkflows={hasWorkflows}
              />
            ) : (
              <div className="text-center py-8 text-[var(--text-muted)] text-sm">
                No parameters available to chart.
              </div>
            )}
          </CardContent>
        </Card>
      )}

      {/* H-P1-59: coarse portrait stacks the chart above a closed "Trials" panel, so the
          table is one tap away without leaving the chart. Table view stays reachable. */}
      {viewMode === 'chart' && coarsePortrait && (
        <CollapsiblePanel title="Trials" icon={<Table2 className="w-4 h-4" />} defaultOpen={false}>
          {configTableEl}
        </CollapsiblePanel>
      )}

      {/* Parallel coordinates view (tuning mode only) */}
      {viewMode === 'parallel' && canShowParallel && (
        <Card>
          <CardContent className="ipad-landscape-bleed">
            <ParallelCoordinatesPlot
              combinations={filteredCombinations}
              paramNames={paramNames}
              metricName={metricName}
              higherIsBetter={higherIsBetter}
            />
          </CardContent>
        </Card>
      )}

      {/* Table view */}
      {viewMode === 'table' && (
        <Card>
          <CardContent>
            {configTableEl}
          </CardContent>
        </Card>
      )}

      {/* Parameter Importance (tuning mode only) */}
      {!isConfigMode && paramImportance.some((p) => p.importance === null || p.importance > 0) && (
        <Card
          title="Parameter Importance"
          subtitle="Variance of metric explained by each parameter"
          collapsible
          defaultCollapsed={false}
          headerActions={
            <Sparkles className="w-4 h-4 text-[var(--accent-text)]" />
          }
        >
          {workflowsShown.length > 1 && (
            <p className="mb-2 text-xs text-[var(--text-muted)]" data-testid="tuning-importance-mixed">
              {MIXED_WORKFLOWS_NOTE(workflowsShown.length)}
            </p>
          )}
          <ParameterImportanceChart
            importances={paramImportance}
          />
        </Card>
      )}

      {/* Top 5 vs Bottom 5 comparison */}
      {top5.length >= 2 && bottom5.length >= 2 && (
        <Card
          title={isConfigMode ? 'Best vs Worst Models' : 'Best vs Worst Configurations'}
          subtitle={isConfigMode ? 'Comparing top and bottom performers' : 'Highlighting parameter differences'}
          collapsible
          defaultCollapsed={false}
          headerActions={
            <GitCompareArrows className="w-4 h-4 text-[var(--accent-text)]" />
          }
        >
          {!isConfigMode && workflowsShown.length > 1 && (
            <p className="mb-2 text-xs text-[var(--text-muted)]" data-testid="tuning-bestworst-mixed">
              {MIXED_WORKFLOWS_NOTE(workflowsShown.length)}
            </p>
          )}
          <div className="ipad-portrait-stack grid grid-cols-1 lg:grid-cols-2 gap-4">
            {/* Top 5 */}
            <div className="ipad-portrait-full">
              <div className="flex items-center gap-2 mb-2">
                <TrendingDown className="w-4 h-4 text-[var(--success)]" />
                <span className="text-sm font-medium text-[var(--success-text)]">
                  Top {top5.length} ({higherIsBetter ? 'Highest' : 'Lowest'} {metricTitle(metricName)})
                </span>
              </div>
              <div className="space-y-1.5">
                {top5.map((combo, idx) => (
                  <ComparisonRow
                    key={idx}
                    combo={combo}
                    variant="top"
                    differingParams={differingParams}
                    isConfigMode={isConfigMode}
                    modelColorMap={modelColorMap}
                  />
                ))}
              </div>
            </div>

            {/* Bottom 5 */}
            <div className="ipad-portrait-full">
              <div className="flex items-center gap-2 mb-2">
                <TrendingUp className="w-4 h-4 text-[var(--destructive)]" />
                <span className="text-sm font-medium text-[var(--destructive-text)]">
                  Bottom {bottom5.length} ({higherIsBetter ? 'Lowest' : 'Highest'} {metricTitle(metricName)})
                </span>
              </div>
              <div className="space-y-1.5">
                {bottom5.map((combo, idx) => (
                  <ComparisonRow
                    key={idx}
                    combo={combo}
                    variant="bottom"
                    differingParams={differingParams}
                    isConfigMode={isConfigMode}
                    modelColorMap={modelColorMap}
                  />
                ))}
              </div>
            </div>
          </div>

          {/* Differing params legend (tuning mode only) */}
          {!isConfigMode && differingParams.size > 0 && (
            <div className="mt-3 pt-3 border-t border-[var(--border-secondary)]">
              <span className="text-xs text-[var(--text-muted)]">
                Key differentiators:{' '}
                {[...differingParams].map((p, i) => (
                  <span key={p}>
                    {i > 0 && ', '}
                    <span className="font-medium text-[var(--text-secondary)]">{p}</span>
                  </span>
                ))}
              </span>
            </div>
          )}
        </Card>
      )}
      </>
      )}
    </div>
  );
}

/** Said where a summary compares configurations of several workflows together. */
const MIXED_WORKFLOWS_NOTE = (n: number) =>
  `This compares the configurations of ${n} workflows together, and they do not share a search space. Use "Show only" in Selected configuration to see one model on its own.`;

// ============================================
// Selected configuration per workflow
// ============================================

/** A cell's column name, shown only below `sm` where the table is stacked. */
function PhoneCellLabel({ children }: { children: React.ReactNode }) {
  return (
    <span className="mr-2 font-sans text-xs text-[var(--text-muted)] sm:hidden">
      {children}
    </span>
  );
}

function SelectedConfigurations({
  rows,
  metricName,
  workflowsShown,
  canFilter,
  onShowOnly,
  onShowAll,
}: {
  rows: WorkflowSelection<TuneCombination>[];
  metricName: string;
  /** Workflows the filters leave on screen. */
  workflowsShown: string[];
  /** False when there is one workflow, so there is nothing to narrow to. */
  canFilter: boolean;
  onShowOnly: (wflowId: string) => void;
  onShowAll: () => void;
}) {
  const paramList = (params: Record<string, unknown>) => (
    <span className="flex flex-wrap gap-1.5">
      {Object.entries(params).map(([key, val]) => (
        <span
          key={key}
          className="inline-flex items-center px-2 py-0.5 rounded-md text-xs font-mono bg-[var(--bg-tertiary)] text-[var(--text-primary)]"
        >
          <span className="text-[var(--text-muted)] mr-1">{key}:</span>
          {formatParamValue(val)}
        </span>
      ))}
    </span>
  );
  return (
    <Card>
      <CardHeader>
        <div className="flex items-center gap-2 flex-wrap">
          <Trophy className="w-4 h-4 text-[var(--accent-text)]" aria-hidden="true" />
          <span className="font-medium text-[var(--text-primary)]">Selected configuration</span>
          <span className="text-xs text-[var(--text-muted)]">
            The parameters tuning chose for each model
          </span>
        </div>
      </CardHeader>
      <CardContent>
        {/* Below `sm` each model is a stacked block with its own labels: as
            a five-column table at 390px the model name broke a letter per line
            and "1-SE alternative" and "Show only" sat off screen. */}
        <div className="overflow-x-auto">
          <table className="w-full text-sm max-sm:block" data-testid="tuning-selected-configurations">
            <thead className="max-sm:sr-only">
              <tr className="border-b border-[var(--border-primary)] text-left text-xs text-[var(--text-muted)]">
                <th scope="col" className="py-2 pr-3 font-medium">Model</th>
                <th scope="col" className="py-2 pr-3 font-medium">Selected parameters</th>
                <th scope="col" className="py-2 pr-3 font-medium text-right">{metricTitle(metricName)}</th>
                <th scope="col" className="py-2 pr-3 font-medium text-right">Std</th>
                <th scope="col" className="py-2 pr-3 font-medium">1-SE alternative</th>
                {canFilter && <th scope="col" className="py-2 font-medium"><span className="sr-only">Filter</span></th>}
              </tr>
            </thead>
            <tbody className="max-sm:block">
              {rows.map((row) => {
                const only =
                  row.wflowId !== null && workflowsShown.length === 1 && workflowsShown[0] === row.wflowId;
                return (
                  <tr
                    key={row.wflowId ?? 'run'}
                    data-testid="tuning-selected-row"
                    data-wflow={row.wflowId ?? ''}
                    className="border-b border-[var(--border-primary)] last:border-0 align-top max-sm:block max-sm:py-2"
                  >
                    <th scope="row" className="py-2 pr-3 text-left font-normal text-[var(--text-primary)] [overflow-wrap:anywhere] max-sm:block max-sm:py-1 max-sm:pr-0">
                      {row.wflowId ?? row.model ?? 'This run'}
                      {row.wflowId && row.model && (
                        <span className="block text-xs text-[var(--text-muted)]">{row.model}</span>
                      )}
                    </th>
                    <td className="py-2 pr-3 max-sm:block max-sm:py-1 max-sm:pr-0">
                      <PhoneCellLabel>Selected parameters</PhoneCellLabel>
                      {paramList(row.bestParams)}
                    </td>
                    <td className="py-2 pr-3 text-right font-mono text-[var(--text-primary)] max-sm:block max-sm:py-1 max-sm:pr-0 max-sm:text-left">
                      <PhoneCellLabel>{metricTitle(metricName)}</PhoneCellLabel>
                      {row.best ? formatMetricValue(row.best.mean, metricName) : '-'}
                    </td>
                    <td className="py-2 pr-3 text-right font-mono text-[var(--text-secondary)] max-sm:block max-sm:py-1 max-sm:pr-0 max-sm:text-left">
                      <PhoneCellLabel>Std</PhoneCellLabel>
                      {row.best?.std != null ? formatMetricValue(row.best.std, metricName) : '-'}
                    </td>
                    <td className="py-2 pr-3 max-sm:block max-sm:py-1 max-sm:pr-0">
                      <PhoneCellLabel>1-SE alternative</PhoneCellLabel>
                      {row.oneSeParams ? (
                        <span className="flex flex-wrap items-center gap-1.5">
                          {paramList(row.oneSeParams)}
                          {row.oneSe && (
                            <span className="text-xs font-mono text-[var(--text-secondary)]">
                              {formatMetricValue(row.oneSe.mean, metricName)}
                            </span>
                          )}
                        </span>
                      ) : (
                        <span className="text-xs text-[var(--text-muted)]">Same as selected</span>
                      )}
                    </td>
                    {canFilter && (
                      <td className="py-2 max-sm:block max-sm:pt-1">
                        {row.wflowId !== null && (
                          <button
                            type="button"
                            aria-pressed={only}
                            aria-label={
                              only ? `Show all models again` : `Show only ${row.wflowId}`
                            }
                            onClick={() => (only ? onShowAll() : onShowOnly(row.wflowId as string))}
                            className="inline-flex items-center justify-center whitespace-nowrap rounded-md border border-[var(--border-secondary)] px-2.5 py-1 max-sm:min-h-11 text-xs font-medium text-[var(--text-primary)] hover:bg-[var(--bg-tertiary)] transition-colors"
                          >
                            {only ? 'Show all' : 'Show only'}
                          </button>
                        )}
                      </td>
                    )}
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </CardContent>
    </Card>
  );
}

// ============================================
// Engine Badge Sub-component
// ============================================

const ENGINE_COLORS: Record<string, { bg: string; text: string; border: string }> = {
  sklearn: { bg: 'bg-orange-500/15', text: 'text-orange-400', border: 'border-orange-500/25' },
  xgboost: { bg: 'bg-blue-500/15', text: 'text-blue-400', border: 'border-blue-500/25' },
  lightgbm: { bg: 'bg-green-500/15', text: 'text-green-400', border: 'border-green-500/25' },
  catboost: { bg: 'bg-yellow-500/15', text: 'text-yellow-400', border: 'border-yellow-500/25' },
  statsmodels: { bg: 'bg-purple-500/15', text: 'text-purple-400', border: 'border-purple-500/25' },
  prophet: { bg: 'bg-cyan-500/15', text: 'text-cyan-400', border: 'border-cyan-500/25' },
  statsforecast: { bg: 'bg-teal-500/15', text: 'text-teal-400', border: 'border-teal-500/25' },
  pymc: { bg: 'bg-pink-500/15', text: 'text-pink-400', border: 'border-pink-500/25' },
  pygam: { bg: 'bg-indigo-500/15', text: 'text-indigo-400', border: 'border-indigo-500/25' },
  econml: { bg: 'bg-rose-500/15', text: 'text-rose-400', border: 'border-rose-500/25' },
  skforecast: { bg: 'bg-sky-500/15', text: 'text-sky-400', border: 'border-sky-500/25' },
};

function EngineBadge({ engine }: { engine: string }) {
  const colors = ENGINE_COLORS[engine.toLowerCase()] || {
    bg: 'bg-slate-500/15',
    text: 'text-slate-400',
    border: 'border-slate-500/25',
  };

  return (
    <span
      className={`inline-flex items-center gap-1 px-1.5 py-0.5 rounded text-xs font-medium border ${colors.bg} ${colors.text} ${colors.border}`}
    >
      <Cpu className="w-3 h-3" />
      {engine}
    </span>
  );
}

// ============================================
// Comparison Row Sub-component (Top/Bottom 5)
// ============================================

function ComparisonRow({
  combo,
  variant,
  differingParams,
  isConfigMode,
  modelColorMap,
}: {
  combo: TuneCombination;
  variant: 'top' | 'bottom';
  differingParams: Set<string>;
  isConfigMode: boolean;
  modelColorMap: Map<string, string>;
}) {
  const isTop = variant === 'top';
  // Token-driven accent: top performers read as --success, bottom as --destructive.
  // Both adapt per palette (so light mode passes contrast) unlike the prior raw
  // emerald/red Tailwind classes (which were also dynamic and JIT-unsafe).
  const accentVar = isTop ? '--success' : '--destructive';

  return (
    <div
      className={`flex items-center gap-2 px-2.5 py-1.5 rounded-md bg-[color-mix(in_srgb,var(${accentVar})_5%,transparent)] border border-[color-mix(in_srgb,var(${accentVar})_10%,transparent)] text-xs`}
    >
      <span className={`font-mono font-semibold text-[var(${accentVar}-text)] w-16 text-right flex-shrink-0`}>
        {formatMetricValue(combo.mean, combo.metric)}
      </span>
      <div className="flex flex-wrap gap-1.5 min-w-0 items-center">
        {/* Model badge */}
        {combo.model && (
          <span
            className="inline-flex items-center px-1.5 py-0.5 rounded text-xs font-semibold"
            style={{
              backgroundColor: `${modelColorMap.get(combo.model) || '#64748b'}15`,
              color: modelColorMap.get(combo.model) || '#64748b',
            }}
          >
            {combo.model}
          </span>
        )}
        {/* Engine badge */}
        {combo.engine && (
          <EngineBadge engine={combo.engine} />
        )}
        {/* Workflow ID */}
        {combo.wflow_id && !combo.model && (
          <span className="text-[var(--text-muted)] truncate max-w-[150px]">
            {combo.wflow_id}
          </span>
        )}
        {/* Group */}
        {combo.group && (
          <span className="text-[var(--text-muted)] italic">
            [{combo.group}]
          </span>
        )}
        {/* Params (only in tuning mode) */}
        {!isConfigMode && Object.entries(combo.params).map(([key, val]) => (
          <span
            key={key}
            className={`inline-flex items-center px-1.5 py-0.5 rounded text-xs font-mono ${
              differingParams.has(key)
                ? `bg-[color-mix(in_srgb,var(${accentVar})_15%,transparent)] text-[var(${accentVar}-text)] font-semibold`
                : 'text-[var(--text-muted)]'
            }`}
          >
            {key}={formatParamValue(val)}
          </span>
        ))}
      </div>
    </div>
  );
}

function TuneSortIcon({
  column,
  sortColumn,
  sortDirection,
}: {
  column: string;
  sortColumn: string;
  sortDirection: SortDirection;
}) {
  if (sortColumn === column) {
    return sortDirection === 'asc'
      ? <ChevronUp className="w-3 h-3" />
      : <ChevronDown className="w-3 h-3" />;
  }
  return <ArrowUpDown className="w-3 h-3 opacity-30" />;
}

// ============================================
// Config Table Sub-component
// ============================================

function ConfigTable({
  combinations,
  paramNames,
  metricName,
  hasWorkflows,
  hasModels,
  hasGroups,
  isConfigMode,
  bestCombo,
  oneSeCombo,
  modelColorMap,
  sortColumn,
  sortDirection,
  onSort,
}: {
  combinations: TuneCombination[];
  paramNames: string[];
  metricName: string;
  hasWorkflows: boolean;
  hasModels: boolean;
  hasGroups: boolean;
  isConfigMode: boolean;
  bestCombo: TuneCombination | null;
  oneSeCombo: TuneCombination | null;
  modelColorMap: Map<string, string>;
  sortColumn: string;
  sortDirection: SortDirection;
  onSort: (column: string) => void;
}) {
  const thClass = "shell-hit px-3 py-2 text-left font-medium text-[var(--text-primary)] border-b border-[var(--border-secondary)] cursor-pointer hover:bg-[var(--bg-tertiary)] select-none";
  const thRightClass = "shell-hit px-3 py-2 text-right font-medium text-[var(--text-primary)] border-b border-[var(--border-secondary)] cursor-pointer hover:bg-[var(--bg-tertiary)] select-none";

  return (
    // The wrapper scrolls in both directions, so it is the header's sticky
    // container: the header sticks to the wrapper's own top edge (top-0). An
    // offset here is applied inside the table and draws the header over the
    // first rows.
    <div
      className={TUNE_TABLE_SCROLL_CLASS}
      data-testid="tuning-table-scroll"
      role="region"
      aria-label="Tuning configurations table"
      tabIndex={0}
    >
      <table className="w-full text-xs">
        <thead className={TUNE_TABLE_HEAD_CLASS} data-testid="tuning-table-head">
          <tr>
            <th className="px-3 py-2 text-left font-medium text-[var(--text-muted)] border-b border-[var(--border-secondary)]">
              #
            </th>
            {/* Model column */}
            {hasModels && (
              <th className={thClass} onClick={() => onSort('model')}>
                <span className="flex items-center gap-1">
                  Model
                  <TuneSortIcon column="model" sortColumn={sortColumn} sortDirection={sortDirection} />
                </span>
              </th>
            )}
            {/* Engine column */}
            {(hasModels || !isConfigMode) && combinations.some(c => c.engine) && (
              <th className={thClass} onClick={() => onSort('engine')}>
                <span className="flex items-center gap-1">
                  Engine
                  <TuneSortIcon column="engine" sortColumn={sortColumn} sortDirection={sortDirection} />
                </span>
              </th>
            )}
            {/* Workflow column */}
            {hasWorkflows && (
              <th className={thClass} onClick={() => onSort('wflow_id')}>
                <span className="flex items-center gap-1">
                  Workflow
                  <TuneSortIcon column="wflow_id" sortColumn={sortColumn} sortDirection={sortDirection} />
                </span>
              </th>
            )}
            {/* Group column */}
            {hasGroups && (
              <th className={thClass} onClick={() => onSort('group')}>
                <span className="flex items-center gap-1">
                  Group
                  <TuneSortIcon column="group" sortColumn={sortColumn} sortDirection={sortDirection} />
                </span>
              </th>
            )}
            {/* Param columns (only in tuning mode) */}
            {!isConfigMode && paramNames.map((p) => (
              <th
                key={p}
                className={thClass}
                onClick={() => onSort(p)}
              >
                <span className="flex items-center gap-1">
                  {p}
                  <TuneSortIcon column={p} sortColumn={sortColumn} sortDirection={sortDirection} />
                </span>
              </th>
            ))}
            {/* Metric column */}
            <th className={thRightClass} onClick={() => onSort('mean')}>
              <span className="flex items-center justify-end gap-1">
                {metricTitle(metricName)}
                <TuneSortIcon column="mean" sortColumn={sortColumn} sortDirection={sortDirection} />
              </span>
            </th>
            {/* Std column */}
            <th
              className="px-3 py-2 text-right font-medium text-[var(--text-muted)] border-b border-[var(--border-secondary)] cursor-pointer hover:bg-[var(--bg-tertiary)] select-none"
              onClick={() => onSort('std')}
            >
              <span className="flex items-center justify-end gap-1">
                std
                <TuneSortIcon column="std" sortColumn={sortColumn} sortDirection={sortDirection} />
              </span>
            </th>
          </tr>
        </thead>
        <tbody>
          {combinations.map((combo, idx) => {
            const isBest = bestCombo && isComboMatch(combo, bestCombo);
            const isOneSe = oneSeCombo && isComboMatch(combo, oneSeCombo) && !isBest;
            const modelColor = combo.model ? modelColorMap.get(combo.model) : undefined;

            return (
              <tr
                key={idx}
                className={`${
                  isBest
                    ? 'bg-[color-mix(in_srgb,var(--accent-text)_10%,transparent)] font-semibold'
                    : isOneSe
                    ? 'bg-[color-mix(in_srgb,var(--info)_10%,transparent)]'
                    : idx % 2 === 0
                    ? 'bg-[var(--bg-primary)]'
                    : 'bg-[var(--bg-tertiary)]'
                } hover:bg-[var(--bg-tertiary)]`}
              >
                <td className="px-3 py-1.5 text-[var(--text-muted)] border-b border-[var(--border-secondary)]">
                  {isBest ? (
                    <Trophy className="w-3.5 h-3.5 text-[var(--accent-text)] inline" />
                  ) : isOneSe ? (
                    <Award className="w-3.5 h-3.5 text-[var(--info)] inline" />
                  ) : (
                    idx + 1
                  )}
                </td>
                {/* Model cell */}
                {hasModels && (
                  <td className="px-3 py-1.5 border-b border-[var(--border-secondary)]">
                    {combo.model ? (
                      <span
                        className="inline-flex items-center px-1.5 py-0.5 rounded text-xs font-medium"
                        style={{
                          backgroundColor: modelColor ? `${modelColor}15` : undefined,
                          color: modelColor,
                        }}
                      >
                        {combo.model}
                      </span>
                    ) : (
                      <span className="text-[var(--text-muted)]">-</span>
                    )}
                  </td>
                )}
                {/* Engine cell */}
                {(hasModels || !isConfigMode) && combinations.some(c => c.engine) && (
                  <td className="px-3 py-1.5 border-b border-[var(--border-secondary)]">
                    {combo.engine ? (
                      <EngineBadge engine={combo.engine} />
                    ) : (
                      <span className="text-[var(--text-muted)]">-</span>
                    )}
                  </td>
                )}
                {/* Workflow cell */}
                {hasWorkflows && (
                  <td className="px-3 py-1.5 text-[var(--text-secondary)] border-b border-[var(--border-secondary)] max-w-[200px] truncate">
                    {combo.wflow_id ?? '-'}
                  </td>
                )}
                {/* Group cell */}
                {hasGroups && (
                  <td className="px-3 py-1.5 text-[var(--text-secondary)] border-b border-[var(--border-secondary)]">
                    {combo.group ?? '-'}
                  </td>
                )}
                {/* Param cells (only in tuning mode) */}
                {!isConfigMode && paramNames.map((p) => (
                  <td
                    key={p}
                    className="px-3 py-1.5 font-mono text-[var(--text-secondary)] border-b border-[var(--border-secondary)]"
                  >
                    {formatParamValue(combo.params[p])}
                  </td>
                ))}
                {/* Metric cell */}
                <td
                  className={`px-3 py-1.5 text-right font-mono border-b border-[var(--border-secondary)] ${
                    isBest ? 'text-[var(--accent-text)]' : isOneSe ? 'text-[var(--info-text)]' : 'text-[var(--text-primary)]'
                  }`}
                >
                  {formatMetricValue(combo.mean, metricName)}
                </td>
                {/* Std cell */}
                <td className="px-3 py-1.5 text-right font-mono text-[var(--text-muted)] border-b border-[var(--border-secondary)]">
                  {combo.std != null ? formatMetricValue(combo.std, metricName) : '-'}
                </td>
              </tr>
            );
          })}
        </tbody>
      </table>
    </div>
  );
}

// ============================================
// Model Comparison Bar Chart (Config Mode)
// ============================================

function ModelComparisonBarChart({
  combinations,
  metricName,
  modelColorMap,
}: {
  combinations: TuneCombination[];
  metricName: string;
  modelColorMap: Map<string, string>;
}) {
  // Subscribes to palette switches, so the error-bar colour below is re-read
  // with the chart chrome. Plotly's own default is a dark grey that cannot be
  // seen on a dark chart.
  usePlotlyThemeLayout();
  const errorBarColor = getPlotlyThemeTokens().text;

  // Build bars: one per combination, grouped by model
  // Sort by metric value (best first = lowest for error metrics)
  const sorted = [...combinations].sort((a, b) => a.mean - b.mean);

  // Build labels using model name, workflow, and group
  const labels = sorted.map((combo) => {
    const parts: string[] = [];
    if (combo.model) parts.push(combo.model);
    if (combo.engine) parts.push(`(${combo.engine})`);
    if (combo.group) parts.push(`[${combo.group}]`);
    if (combo.wflow_id && !combo.model) parts.push(combo.wflow_id);
    return parts.join(' ') || `Config ${sorted.indexOf(combo) + 1}`;
  });

  const values = sorted.map(c => c.mean);
  const stds = sorted.map(c => c.std ?? 0);
  const colors = sorted.map(c =>
    c.model ? (modelColorMap.get(c.model) || '#64748b') : '#64748b'
  );

  // Hover text with full info
  const hoverTexts = sorted.map((combo) => {
    const parts = [`${metricTitle(metricName)}: ${formatMetricValue(combo.mean, metricName)}`];
    if (combo.std != null) parts.push(`std: ${formatMetricValue(combo.std, metricName)}`);
    if (combo.model) parts.push(`Model: ${combo.model}`);
    if (combo.engine) parts.push(`Engine: ${combo.engine}`);
    if (combo.wflow_id) parts.push(`Workflow: ${combo.wflow_id}`);
    if (combo.group) parts.push(`Group: ${combo.group}`);
    return parts.join('<br>');
  });

  // Determine orientation based on number of bars
  const useHorizontal = sorted.length > 8;

  if (sorted.length === 0) {
    return (
      <div className="text-center py-8 text-[var(--text-muted)] text-sm">
        No configurations to display.
      </div>
    );
  }

  if (useHorizontal) {
    return (
      <Plot
        data={[
          {
            type: 'bar' as const,
            orientation: 'h' as const,
            y: labels.reverse(),
            x: values.reverse(),
            error_x: stds.some(s => s > 0) ? {
              type: 'data' as const,
              array: [...stds].reverse(),
              visible: true,
              thickness: 1.5,
              color: errorBarColor,
            } : undefined,
            marker: {
              color: [...colors].reverse(),
              line: { width: 1 },
              opacity: 0.85,
            },
            // The text is the hover label; it is not drawn on the bars.
            text: [...hoverTexts].reverse(),
            textposition: 'none' as const,
            hovertemplate: '%{text}<extra></extra>',
          },
        ]}
        layout={{
          title: {
            text: `Model Performance Comparison (${metricTitle(metricName)})`,
            font: { size: 14 },
          },
          xaxis: {
            title: { text: metricTitle(metricName), font: { size: 12 } },
          },
          yaxis: {
            tickfont: { size: 10 },
            automargin: true,
          },
          margin: { t: 40, r: 20, b: 50, l: 10 },
          height: Math.max(300, sorted.length * 32 + 100),
          showlegend: false,
        }}
        config={{
          displayModeBar: true,
          displaylogo: false,
          modeBarButtonsToRemove: ['lasso2d', 'select2d'],
          responsive: true,
        }}
        style={{ width: '100%' }}
      />
    );
  }

  // Vertical bar chart for fewer models
  return (
    <Plot
      data={[
        {
          type: 'bar' as const,
          x: labels,
          y: values,
          error_y: stds.some(s => s > 0) ? {
            type: 'data' as const,
            array: stds,
            visible: true,
            thickness: 1.5,
            color: errorBarColor,
          } : undefined,
          marker: {
            color: colors,
            line: { width: 1 },
            opacity: 0.85,
          },
          // The text is the hover label; it is not drawn on the bars.
          text: hoverTexts,
          textposition: 'none' as const,
          hovertemplate: '%{text}<extra></extra>',
        },
      ]}
      layout={{
        title: {
          text: `Model Performance Comparison (${metricTitle(metricName)})`,
          font: { size: 14 },
        },
        xaxis: {
          tickfont: { size: 10 },
          tickangle: labels.some(l => l.length > 15) ? -30 : 0,
          automargin: true,
        },
        yaxis: {
          title: { text: metricTitle(metricName), font: { size: 12 } },
        },
        margin: { t: 40, r: 20, b: 80, l: 60 },
        height: 400,
        showlegend: false,
      }}
      config={{
        displayModeBar: true,
        displaylogo: false,
        modeBarButtonsToRemove: ['lasso2d', 'select2d'],
        responsive: true,
      }}
      style={{ width: '100%' }}
    />
  );
}

// ============================================
// Scatter Plot Sub-component (Tuning Mode)
// ============================================

/** Container width below which the unfaceted scatter uses its narrow layout. */
const SCATTER_NARROW_PX = 640;

/** Gap between the plot area and a legend placed under the x-axis title. */
const LEGEND_BELOW_GAP_PX = 58;

/**
 * Gap between the y tick labels and the y-axis title. The tick labels' width
 * follows the metric's scale and precision, so the axis reserves its own left
 * margin (automargin) and the title sits this far outside the widest label;
 * a fixed margin lets the title run into the labels once they outgrow it.
 */
const Y_TITLE_STANDOFF_PX = 2;

/**
 * A horizontal legend under the x-axis title. Plotly places legends in paper
 * units of the plot area, so the gap in pixels is converted with the plot
 * height the margins leave. The entries share one row while they fit the plot
 * width; when they do not, Plotly wraps them onto further rows (one entry per
 * row at phone width) and grows the bottom margin to hold them.
 */
function legendBelowPlot(height: number, margin: { t: number; b: number }): Partial<Plotly.Legend> {
  const plotHeight = Math.max(1, height - margin.t - margin.b);
  return {
    bgcolor: 'rgba(0,0,0,0)',
    orientation: 'h',
    x: 0,
    xanchor: 'left',
    y: -LEGEND_BELOW_GAP_PX / plotHeight,
    yanchor: 'top',
  };
}

function TuningScatterPlot({
  combinations,
  paramName,
  metricName,
  bestCombos,
  oneSeCombos,
  hasWorkflows,
  panel = false,
  yTitle,
}: {
  combinations: TuneCombination[];
  paramName: string;
  metricName: string;
  /** Rows each workflow's tuner selected as best (see resolveSelectedCombos). */
  bestCombos: ReadonlySet<TuneCombination>;
  /** Rows each workflow's tuner selected by the 1-SE rule. */
  oneSeCombos: ReadonlySet<TuneCombination>;
  hasWorkflows: boolean;
  /** Facet panel: no chart title and a shorter plot; the figure caption names it. */
  panel?: boolean;
  /** Y-axis title override (defaults to the metric name). */
  yTitle?: string;
}) {
  // Subscribes to palette switches, so the marker colours below are re-read
  // whenever the chart chrome changes.
  usePlotlyThemeLayout();
  const colors = readScatterMarkerColors();
  const { ref: containerRef, width: containerWidth } = useContainerWidth<HTMLDivElement>();
  const narrow = !panel && containerWidth > 0 && containerWidth < SCATTER_NARROW_PX;

  // Separate into best, 1-SE, and normal points
  const normalX: number[] = [];
  const normalY: number[] = [];
  const normalTexts: string[] = [];
  const bestX: number[] = [];
  const bestY: number[] = [];
  const bestTexts: string[] = [];
  const seX: number[] = [];
  const seY: number[] = [];
  const seTexts: string[] = [];
  // Workflows behind the plotted markers: with more than one, each marker is
  // that workflow's own pick and the legend says so.
  const bestWorkflows = new Set<string>();
  const seWorkflows = new Set<string>();

  for (const combo of combinations) {
    // A row without this parameter (another workflow's row) is not plotted.
    const x = numericParam(combo, paramName);
    if (x === null) continue;

    const isBest = bestCombos.has(combo);
    const isOneSe = !isBest && oneSeCombos.has(combo);

    // Build hover text showing the row's own params + model/engine info
    const lines: string[] = [];
    if (combo.model) lines.push(`Model: ${combo.model}`);
    if (combo.engine) lines.push(`Engine: ${combo.engine}`);
    const paramStr = Object.entries(combo.params)
      .filter(([, v]) => hasParamValue(v))
      .map(([k, v]) => `${k}: ${formatParamValue(v)}`)
      .join('<br>');
    lines.push(paramStr);
    lines.push(`${metricTitle(metricName)}: ${formatMetricValue(combo.mean, metricName)}`);
    if (combo.std != null) lines.push(`std: ${formatMetricValue(combo.std, metricName)}`);
    if (hasWorkflows && combo.wflow_id) lines.push(`Workflow: ${combo.wflow_id}`);
    if (combo.group) lines.push(`Group: ${combo.group}`);
    const text = lines.join('<br>');

    if (isBest) {
      bestX.push(x);
      bestY.push(combo.mean);
      bestTexts.push(text);
      bestWorkflows.add(combo.wflow_id ?? '');
    } else if (isOneSe) {
      seX.push(x);
      seY.push(combo.mean);
      seTexts.push(text);
      seWorkflows.add(combo.wflow_id ?? '');
    } else {
      normalX.push(x);
      normalY.push(combo.mean);
      normalTexts.push(text);
    }
  }

  if (normalX.length + bestX.length + seX.length === 0) {
    return (
      <div className="text-center py-8 text-[var(--text-muted)] text-sm">
        No numeric values found for parameter &quot;{paramName}&quot;
      </div>
    );
  }

  // Every marker colour is a concrete colour from the active palette, so a
  // legend entry has one colour in every panel and on every palette.
  const traces: Plotly.Data[] = [
    {
      x: normalX,
      y: normalY,
      type: 'scatter' as const,
      mode: 'markers' as const,
      name: 'Configurations',
      marker: {
        color: colors.normal,
        size: 8,
        opacity: 0.7,
        line: { width: 1, color: colors.outline },
      },
      text: normalTexts,
      hovertemplate: '%{text}<extra></extra>',
    },
  ];

  if (seX.length > 0) {
    traces.push({
      x: seX,
      y: seY,
      type: 'scatter' as const,
      mode: 'markers' as const,
      name: seWorkflows.size > 1 ? '1-SE Rule (per workflow)' : '1-SE Rule',
      marker: {
        color: colors.oneSe,
        size: 12,
        opacity: 0.9,
        symbol: 'diamond',
        line: { width: 1.5, color: colors.outline },
      },
      text: seTexts,
      hovertemplate: '%{text}<extra></extra>',
    });
  }

  if (bestX.length > 0) {
    traces.push({
      x: bestX,
      y: bestY,
      type: 'scatter' as const,
      mode: 'markers' as const,
      name: bestWorkflows.size > 1 ? 'Best (per workflow)' : 'Best',
      marker: {
        color: colors.best,
        size: 14,
        opacity: 1,
        symbol: 'star',
        line: { width: 1.5, color: colors.outline },
      },
      text: bestTexts,
      hovertemplate: '%{text}<extra></extra>',
    });
  }

  const showLegend = traces.length > 1;
  const title = `${paramName} vs ${metricTitle(metricName)}`;
  const height = panel ? 300 : 400;

  // A facet panel is named by its figure caption, so it carries no title, and
  // its legend sits under the x-axis title, clear of the modebar. In a narrow
  // container the unfaceted chart does the same: its title moves above the
  // chart, where the modebar cannot cover it, and the legend moves under the
  // x-axis so the plot keeps its width. Either legend wraps onto further rows
  // when its entries are wider than the plot (see legendBelowPlot). The left
  // margin in each layout is a minimum: the y axis widens it for long tick
  // labels.
  let layout: Partial<Plotly.Layout>;
  if (panel) {
    layout = {
      margin: { t: 36, r: 20, b: showLegend ? 88 : 50, l: 60 },
      legend: {
        bgcolor: 'rgba(0,0,0,0)',
        orientation: 'h',
        x: 0,
        xanchor: 'left',
        y: -0.33,
        yanchor: 'top',
      },
    };
  } else if (narrow) {
    const margin = { t: 40, r: 16, b: showLegend ? 112 : 50, l: 56 };
    layout = { margin, legend: legendBelowPlot(height, margin) };
  } else {
    layout = {
      title: { text: title, font: { size: 14 } },
      margin: { t: 40, r: 20, b: 50, l: 60 },
      legend: { bgcolor: 'rgba(0,0,0,0)' },
    };
  }

  return (
    <div ref={containerRef} className="min-w-0">
      {narrow && <p className="mb-1 text-sm font-medium text-[var(--text-primary)]">{title}</p>}
      <Plot
        data={traces}
        layout={{
          ...layout,
          xaxis: {
            title: { text: paramName, font: { size: 12 } },
          },
          yaxis: {
            title: { text: yTitle ?? metricTitle(metricName), font: { size: 12 }, standoff: Y_TITLE_STANDOFF_PX },
            automargin: true,
          },
          hovermode: 'closest',
          showlegend: showLegend,
          height,
        }}
        config={{
          displayModeBar: true,
          displaylogo: false,
          modeBarButtonsToRemove: ['lasso2d', 'select2d'],
          responsive: true,
        }}
        style={{ width: '100%' }}
      />
    </div>
  );
}

// ============================================
// Parallel Coordinates Sub-component
// ============================================

/** Container width below which the parallel-coordinates chart uses its narrow layout. */
const PARCOORDS_NARROW_PX = 640;

/** Axis tick format: at most 4 significant digits, trailing zeros dropped. */
const PARCOORDS_TICKFORMAT = '.4~g';

const PARCOORDS_TITLE = 'Parallel Coordinates: All Parameters + Metric';

function ParallelCoordinatesPlot({
  combinations,
  paramNames,
  metricName,
  higherIsBetter,
}: {
  combinations: TuneCombination[];
  paramNames: string[];
  metricName: string;
  higherIsBetter: boolean;
}) {
  const { ref: containerRef, width: containerWidth } = useContainerWidth<HTMLDivElement>();
  const narrow = containerWidth > 0 && containerWidth < PARCOORDS_NARROW_PX;

  // Build dimensions for each parameter + metric
  const dimensions: Plotly.PlotDimension[] = [];

  for (const param of paramNames) {
    const values = combinations.map(c => {
      const v = c.params[param];
      if (typeof v === 'number') return v;
      if (typeof v === 'string') {
        const n = Number(v);
        if (!isNaN(n)) return n;
      }
      return null;
    });

    // Check if all values are numeric
    const numericValues = values.filter((v): v is number => v !== null);

    if (numericValues.length === combinations.length) {
      // All numeric -- continuous axis
      dimensions.push({
        label: param,
        values: numericValues,
        range: [Math.min(...numericValues), Math.max(...numericValues)],
        tickformat: PARCOORDS_TICKFORMAT,
      });
    } else {
      // Mixed/categorical (or some rows lack the parameter) -- encode as
      // integers: numbers in numeric order, then text, then "n/a" for rows
      // without a value.
      const MISSING = '\u0000missing';
      const keyOf = (c: TuneCombination) =>
        hasParamValue(c.params[param]) ? String(c.params[param]) : MISSING;
      const uniqueVals = [...new Set(combinations.map(keyOf))].sort((a, b) => {
        if (a === MISSING || b === MISSING) return a === MISSING ? (b === MISSING ? 0 : 1) : -1;
        const na = Number(a);
        const nb = Number(b);
        const aNum = a.trim() !== '' && Number.isFinite(na);
        const bNum = b.trim() !== '' && Number.isFinite(nb);
        if (aNum && bNum) return na - nb;
        if (aNum !== bNum) return aNum ? -1 : 1;
        return a.localeCompare(b);
      });
      const valMap = new Map(uniqueVals.map((v, i) => [v, i]));
      dimensions.push({
        label: param,
        values: combinations.map(c => valMap.get(keyOf(c)) ?? 0),
        tickvals: uniqueVals.map((_, i) => i),
        ticktext: uniqueVals.map((v) => {
          if (v === MISSING) return 'n/a';
          const n = Number(v);
          // Same 4 significant digits as the continuous axes' PARCOORDS_TICKFORMAT.
          return v.trim() !== '' && Number.isFinite(n) ? String(Number(n.toPrecision(4))) : v;
        }),
        range: [0, Math.max(uniqueVals.length - 1, 1)],
      });
    }
  }

  // Add metric as the last axis
  const metricValues = combinations.map(c => c.mean);
  const metricMin = Math.min(...metricValues);
  const metricMax = Math.max(...metricValues);

  dimensions.push({
    label: metricTitle(metricName),
    values: metricValues,
    range: [metricMin, metricMax],
    tickformat: PARCOORDS_TICKFORMAT,
  });

  // Color by metric value -- direction-aware: for error metrics (lower is
  // better) low=green/high=red; for metrics like R²/MDA (higher is better)
  // the scale is reversed so the genuinely best values still read as green.
  const colorscale: [number, string][] = higherIsBetter
    ? [
        [0, '#ef4444'],    // worst (low) = red
        [0.25, '#f87171'],
        [0.5, '#fbbf24'],  // middle = amber
        [0.75, '#34d399'],
        [1, '#10b981'],    // best (high) = emerald green
      ]
    : [
        [0, '#10b981'],    // best (low) = emerald green
        [0.25, '#34d399'],
        [0.5, '#fbbf24'],  // middle = amber
        [0.75, '#f87171'],
        [1, '#ef4444'],    // worst (high) = red
      ];

  // Narrow containers (phones): the title moves out of the SVG so it wraps
  // instead of clipping under the modebar, the top margin clears the modebar
  // above the axis labels, and the colourbar gives its width back to the axes
  // (the metric axis already carries the same scale).
  return (
    <div ref={containerRef} className="min-w-0">
      {narrow && (
        <p className="mb-1 text-sm font-medium text-[var(--text-primary)]">{PARCOORDS_TITLE}</p>
      )}
      <Plot
        data={[
          {
            type: 'parcoords' as const,
            line: {
              color: metricValues,
              colorscale,
              cmin: metricMin,
              cmax: metricMax,
              showscale: !narrow,
              // No font colours: Plotly fills colourbar and axis fonts from
              // layout.font, which SafePlot sets from the active palette.
              colorbar: {
                title: { text: metricTitle(metricName), font: { size: 11 } },
                thickness: 15,
                len: 0.8,
              },
            },
            dimensions,
            labelfont: { size: 11 },
            tickfont: { size: 10 },
            rangefont: { size: 10 },
          } as unknown as Plotly.Data,
        ]}
        layout={
          narrow
            ? { margin: { t: 72, r: 28, b: 30, l: 44 }, height: 450 }
            : {
                title: { text: PARCOORDS_TITLE, font: { size: 14 } },
                margin: { t: 50, r: 80, b: 30, l: 80 },
                height: 450,
              }
        }
        config={{
          displayModeBar: true,
          displaylogo: false,
          responsive: true,
        }}
        style={{ width: '100%' }}
      />
    </div>
  );
}

// ============================================
// Parameter Importance Sub-component
// ============================================

/** Names the parameters whose share of variance cannot be estimated, and why. */
function NotEstimableNote({ params }: { params: string[] }) {
  if (params.length === 0) return null;
  return (
    <p className="mt-2 text-xs text-[var(--text-muted)]">
      Not estimable: {params.join(', ')}. Each of {params.length === 1 ? 'its' : 'their'} values
      was tried in a single configuration, so the share of variance would be 100% whatever
      the metric did.
    </p>
  );
}

function ParameterImportanceChart({
  importances,
}: {
  importances: ParamImportance[];
}) {
  const notEstimable = importances.filter((p) => p.importance === null).map((p) => p.param);
  // Filter out zero-importance and take meaningful ones
  const filtered = importances.filter(
    (p): p is { param: string; importance: number } => p.importance !== null && p.importance > 0.001,
  );

  if (filtered.length === 0) {
    return notEstimable.length > 0 ? (
      <NotEstimableNote params={notEstimable} />
    ) : (
      <div className="text-center py-6 text-[var(--text-muted)] text-sm">
        All parameters have similar impact on the metric.
      </div>
    );
  }

  // Sort by importance descending (already sorted, but ensure)
  const sorted = [...filtered].sort((a, b) => b.importance - a.importance);

  // Generate bar colors: gradient from emerald to muted
  const barColors = sorted.map((_, i) => {
    const t = sorted.length > 1 ? i / (sorted.length - 1) : 0;
    const r = Math.round(16 + t * (148 - 16));
    const g = Math.round(185 + t * (163 - 185));
    const b = Math.round(129 + t * (184 - 129));
    return `rgb(${r},${g},${b})`;
  });

  return (
    <>
      <Plot
        data={[
          {
            type: 'bar' as const,
            orientation: 'h' as const,
            y: sorted.map(p => p.param).reverse(),
            x: sorted.map(p => p.importance * 100).reverse(),
            marker: {
              color: [...barColors].reverse(),
              line: { width: 0 },
            },
            text: sorted.map(p => `${(p.importance * 100).toFixed(1)}%`).reverse(),
            textposition: 'outside' as const,
            // Value labels sit past the bar end; let them run into the right
            // margin instead of being cut at the axis edge on narrow screens.
            cliponaxis: false,
            textfont: { size: 11 },
            hovertemplate: '%{y}: %{x:.1f}% importance<extra></extra>',
          },
        ]}
        layout={{
          title: {
            text: 'Parameter Importance (% variance explained)',
            font: { size: 13 },
          },
          xaxis: {
            title: { text: 'Importance (%)', font: { size: 11 } },
            range: [0, Math.max(...sorted.map(p => p.importance * 100)) * 1.35],
          },
          yaxis: {
            tickfont: { size: 11 },
            automargin: true,
          },
          margin: { t: 40, r: 60, b: 40, l: 10 },
          height: Math.max(180, sorted.length * 40 + 80),
          showlegend: false,
        }}
        config={{
          displayModeBar: false,
          responsive: true,
        }}
        style={{ width: '100%' }}
      />
      <NotEstimableNote params={notEstimable} />
    </>
  );
}

export default TuningExplorer;
