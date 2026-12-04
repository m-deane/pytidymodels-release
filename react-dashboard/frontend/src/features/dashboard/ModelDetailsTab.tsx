/**
 * Model Details Tab - Deep dive into single model analysis
 * Features: Metrics, Coefficients, Time Series, Residual Diagnostics, Traffic Lights
 * Uses only real workflow data from resultsStore - no mock data
 */

import { useState, useEffect, useMemo, useRef, useCallback, Suspense, lazy } from 'react';
import { BarChart3, TrendingUp, AlertTriangle, CheckCircle, XCircle, Activity, Info, ChevronDown, ChevronUp, AlertCircle, Database, HelpCircle, Download, Filter, Columns, Rows, Printer, Loader2, GitBranch, Save } from 'lucide-react';
import { SafePlot as Plot } from '../../components/charts/SafePlot';
import { Card, CardHeader, CardContent } from '../../components/ui/Card';
import { Select } from '../../components/ui/Select';
import { DataTable, type Column } from '../../components/ui/DataTable';
import { Badge } from '../../components/ui/Badge';
import { Tooltip } from '../../components/ui/Tooltip';
import { useThemeStore } from '../../store/themeStore';
import { useResultsStore, serverBacked } from '../../store/resultsStore';
import type { CoefficientRow, OutputRow } from '../../types/modelResults';
import { METRIC_DEFINITIONS, DIAGNOSTIC_DEFINITIONS, COEFFICIENT_DEFINITIONS } from '../../data/technicalDefinitions';
import { Button } from '../../components/ui/Button';
import { exportCoefficientsToCSV, exportOutputsToCSV, exportToCSV } from '../../utils/csvExport';
import { formatMetric as formatMetricCentral } from '../../utils/numberFormat';
import { ACFPACFPlot } from '../../components/charts/ACFPACFPlot';
import { PredictionIntervalBands } from '../../components/charts/PredictionIntervalBands';
import { ForecastActualsChart } from '../../components/charts/ForecastActualsChart';
import { CoefficientForestPlot } from '../../components/charts/CoefficientForestPlot';
import { ImportedFeatureNotice } from './ImportedFeatureNotice';
import { SignViolationBanner } from './SignViolationBanner';
import { RunIssuesBanner } from './RunIssuesBanner';
import { CVFoldChart } from '../../components/charts/CVFoldChart';
import { ChartEmptyState } from '../../components/charts/ChartEmptyState';
// MD-C: EDAResidualPlotChart (the duplicate OLS-smoother residual card) is no
// longer used in Details — the Diagnostics → Residuals view is canonical.
import { apiClient } from '../../services/apiClient';
import { ScatterExplorer } from '../../components/charts/ScatterExplorer';
import { columnSplit, datePartSplits } from '../../components/charts/scatterExplorerData';
import { getPlotlySemanticColors } from '../../components/charts/plotlyTheme';
import {
  getPlotThemeColors,
  MODEBAR_TITLE_MARGIN_TOP,
  plotConfig,
  titleBelowModebar,
} from '../../components/charts/plotTheme';
import { useGlobalFilters } from '../../hooks/useGlobalFilters';
import { useNavigationStore } from '../../store/navigationStore';
import {
  selectedKeyFor,
  useModelSelectionStore,
  viewFor,
  writeSelectionToUrl,
} from '../../store/modelSelectionStore';
import { useOnboardingStore } from '../../store/onboardingStore';
import { NoRunEmptyState } from '../../components/common/NoRunEmptyState';
import { toast } from '../../components/ui/toastStore';
import {
  getMetricColor,
  getMetricRating,
  classifyVif,
} from '../../utils/metricThresholds';
import { STATUS_TEXT, STATUS_WORD } from '../../utils/statusColors';
import { fetchApi } from '../../api/client';
import {
  pickCvFoldRow,
  selectModelCoefficients,
  isFeatureImportanceSet,
  normalQQPoints,
  activeCvFoldMetric,
  cvFoldMetricName,
  cvFoldSeriesByMetric,
  type CvFoldBar,
  detailsFilterOptions,
  visibleDetailsFilters,
  isUngroupedLabel,
  formatPValueCell,
  POOLED_COEFFICIENTS_LABEL,
  FIT_KIND_TEXT,
  allGroupsLabel,
  modelFitKinds,
  modelSelectionKey,
  modelSelectionOptions,
  parseModelSelectionKey,
  coefficientReportCells,
} from './modelDetailsHelpers';
import {
  CHANGE_TONE_CLASS,
  computedDiagnosticRows,
  diagnosticsRowsLabel,
  overfitNote,
  residualChecks,
  storedDiagnosticRows,
  trainTestChange,
  type CheckStatus,
} from './detailsMetricHelpers';
import { flattenSelectedFeatures } from '../../utils/selectedFeatures';
import { outputDay, outputTimestamp } from '../../utils/outputDates';

const ModelDiagnosticsPanel = lazy(() => import('../../components/diagnostics/ModelDiagnosticsPanel'));

type AggregationLevel = 'D' | 'W' | 'M' | 'Q' | 'Y' | 'ML' | 'S';
// SHAP, Relationships (PDP / ICE / ALE) and the Story live on the Explain tab
// (features/explain/ExplainTab).
type AnalysisView = 'forecast' | 'residuals' | 'residual_histogram' | 'residual_qq' | 'acf' | 'scatter' | 'cv_folds' | 'coefficients' | 'coefficients_table' | 'model_diagnostics';
const ANALYSIS_VIEWS: readonly AnalysisView[] = [
  'forecast', 'residuals', 'residual_histogram', 'residual_qq', 'acf', 'scatter', 'cv_folds',
  'coefficients', 'coefficients_table', 'model_diagnostics',
];
type MetricSplitView = 'overall' | 'train' | 'test' | 'cv';
type SplitType = 'test' | 'train' | 'all';
type TableViewMode = 'long' | 'wide';
type TableAggFunc = 'mean' | 'sum' | 'count';

const AGGREGATION_OPTIONS = [
  { value: 'D', label: 'Daily' },
  { value: 'W', label: 'Weekly' },
  { value: 'M', label: 'Monthly' },
  { value: 'Q', label: 'Quarterly' },
  { value: 'Y', label: 'Yearly' },
  { value: 'ML', label: 'Month Name' },
  { value: 'S', label: 'Split' },
];

// Helper functions
// CD-7: thin wrapper over the centralized `formatMetric` so every figure in
// Details flows through one formatter (and one decimal-precision store).
function formatMetric(value: number, decimals: number = 2): string {
  return formatMetricCentral(value, { precision: decimals, grouping: false });
}

/** A KPI score by metric name: unit, stored Decimals setting, dash when missing. */
function kpi(metric: string, value: number | null | undefined): string {
  return formatMetricCentral(metric, value, { fallback: '\u2014' });
}

// getMetricColor is imported from '../../utils/metricThresholds'

function getTrafficLightColor(status: CheckStatus): string {
  if (status === 'none') return 'var(--text-muted)';
  return status === 'pass' ? 'var(--success)' : status === 'warning' ? 'var(--warning)' : 'var(--destructive)';
}

/**
 * Aggregate output rows by a date aggregation level.
 * Returns sorted, date-keyed groups with mean values.
 */
function aggregateOutputs(
  outputs: Array<{
    date?: Date | string;
    actuals: number;
    fitted: number;
    residuals: number;
    split?: string;
  }>,
  aggregation: AggregationLevel,
): Array<{
  period: string;
  date: Date | null;
  actuals: number;
  fitted: number;
  residuals: number;
  count: number;
  split?: string;
}> {
  if (outputs.length === 0) return [];

  const sorted = [...outputs].sort((a, b) => {
    if (!a.date || !b.date) return 0;
    const dateA = typeof a.date === 'string' ? new Date(a.date) : a.date;
    const dateB = typeof b.date === 'string' ? new Date(b.date) : b.date;
    return dateA.getTime() - dateB.getTime();
  });

  const groups = new Map<string, typeof sorted>();

  sorted.forEach(output => {
    let key: string;
    if (!output.date) return;
    const date = typeof output.date === 'string' ? new Date(output.date) : output.date;

    if (aggregation === 'S') {
      key = output.split || 'unknown';
    } else if (aggregation === 'ML') {
      key = date.toLocaleString('default', { month: 'long' });
    } else if (aggregation === 'D') {
      key = outputDay(output.date) ?? '';
    } else if (aggregation === 'W') {
      const year = date.getFullYear();
      const week = Math.ceil((date.getTime() - new Date(year, 0, 1).getTime()) / (7 * 24 * 60 * 60 * 1000));
      key = `${year}-W${week.toString().padStart(2, '0')}`;
    } else if (aggregation === 'M') {
      key = `${date.getFullYear()}-${(date.getMonth() + 1).toString().padStart(2, '0')}`;
    } else if (aggregation === 'Q') {
      const quarter = Math.ceil((date.getMonth() + 1) / 3);
      key = `${date.getFullYear()}-Q${quarter}`;
    } else if (aggregation === 'Y') {
      key = date.getFullYear().toString();
    } else {
      key = outputDay(output.date) ?? '';
    }

    if (!groups.has(key)) {
      groups.set(key, []);
    }
    groups.get(key)!.push(output);
  });

  return Array.from(groups.entries()).map(([period, items]) => {
    const count = items.length;
    const actuals = items.reduce((sum, item) => sum + item.actuals, 0) / count;
    const fitted = items.reduce((sum, item) => sum + item.fitted, 0) / count;
    const residuals = items.reduce((sum, item) => sum + item.residuals, 0) / count;
    const firstDate = items[0].date
      ? (typeof items[0].date === 'string' ? new Date(items[0].date) : items[0].date)
      : null;

    return { period, date: firstDate, actuals, fitted, residuals, count, split: items[0].split };
  });
}

/** Actual vs Fitted: the columns and splits handed to the shared scatter explorer. */
const FIT_SCATTER_COLUMNS = [
  { value: 'fitted', label: 'Fitted Values' },
  { value: 'actuals', label: 'Actual Values' },
  { value: 'residuals', label: 'Residuals' },
];
const FIT_SCATTER_DATE_SPLITS = datePartSplits('date');
const FIT_SCATTER_SPLIT = columnSplit('split', 'Split');
const FIT_SCATTER_GROUP = columnSplit('group', 'Group');
const FIT_SCATTER_IDENTITY = { x: 'fitted', y: 'actuals', name: 'Perfect Fit' };

/**
 * Marks a view that shows the pooled model (one fit on every group) for the
 * selected group, which has no fit of its own.
 */
function PooledBadge({ title }: { title?: string }) {
  return (
    <span
      className="inline-block text-xs px-1.5 py-0.5 rounded bg-[var(--bg-tertiary)] text-[var(--text-muted)] font-mono"
      title={title ?? 'One model was fitted on every group; this view shows that pooled model'}
    >
      {POOLED_COEFFICIENTS_LABEL}
    </span>
  );
}

export function ModelDetailsTab() {
  const { theme } = useThemeStore();
  const isDark = theme === 'dark';
  const printRef = useRef<HTMLDivElement>(null);

  // Get data from results store
  const { getActiveResult, hydrated } = useResultsStore();
  const activeResult = getActiveResult();

  // Global dashboard filters
  const globalFilters = useGlobalFilters();
  // Check for real data in outputs OR modelStats (for grouped results, outputs may be empty)
  const hasRealData = activeResult && (activeResult.outputs.length > 0 || activeResult.modelStats.length > 0);

  // Filter state - same as ModelComparisonTab for consistency
  const [filterWorkflow, setFilterWorkflow] = useState<string>('');
  const [filterModelType, setFilterModelType] = useState<string>('');
  const [filterModelId, setFilterModelId] = useState<string>('');
  const [filterGroup, setFilterGroup] = useState<string>('');
  // The filter grid starts closed on a phone-width screen, behind the card's
  // header, so the model picker and the first results are on the first screen.
  const [filtersExpanded, setFiltersExpanded] = useState(
    () =>
      !(
        typeof window !== 'undefined' &&
        typeof window.matchMedia === 'function' &&
        window.matchMedia('(max-width: 639px)').matches
      ),
  );

  // Split filter for chart data (test/train/all)
  const [splitFilter, setSplitFilter] = useState<SplitType>('all');

  // Selected model: composite key "modelId::group". It lives in
  // modelSelectionStore, shared with the Explain tab, so the model inspected
  // here is the model explained there and a return to this tab keeps it.
  const selectionRunId = activeResult?.jobId || activeResult?.id || '';
  const selectedModelKey = useModelSelectionStore((s) => selectedKeyFor(s, selectionRunId));
  const setSelectedModelKey = useCallback(
    (key: string) => useModelSelectionStore.getState().setSelectedKey(selectionRunId, key),
    [selectionRunId],
  );


  // Pick up focusModelId from navigation store (set when clicking from comparison tab)
  const { focusModelId, clearFocusModelId } = useNavigationStore();
  useEffect(() => {
    if (focusModelId) {
      setSelectedModelKey(focusModelId);
      clearFocusModelId();
    }
  }, [focusModelId, clearFocusModelId, setSelectedModelKey]);
  const [aggregation, setAggregation] = useState<AggregationLevel>('M');
  const [tableAggregation, setTableAggregation] = useState<AggregationLevel>('M');
  // The view last shown on this tab (or named by the link the page was opened with).
  const analysisView = useModelSelectionStore((s) =>
    viewFor(s, 'details', ANALYSIS_VIEWS, 'forecast'),
  );
  const setAnalysisView = useCallback(
    (view: AnalysisView) => useModelSelectionStore.getState().setView('details', view),
    [],
  );
  // True while the Coefficients view is shown only because the model has no
  // output rows (see the MD-2 effect); a view the user chose is never undone.
  const coefficientsByFallback = useRef(false);

  // Mirror model, group and view in the query string so a reload or a copied
  // link opens the same model and view; leaving the tab removes them.
  useEffect(() => {
    if (selectedModelKey) writeSelectionToUrl({ modelKey: selectedModelKey, view: analysisView }, 'details');
  }, [selectedModelKey, analysisView]);
  useEffect(() => () => writeSelectionToUrl(null), []);
  const [metricSplitView, setMetricSplitView] = useState<MetricSplitView>('overall');

  // Save model state (ME-4)
  const [savingModel, setSavingModel] = useState(false);

  // Prediction interval state
  const [showPredIntervals, setShowPredIntervals] = useState(false);
  const [predIntervalData, setPredIntervalData] = useState<{
    dates: string[];
    pred: number[];
    pred_lower: number[];
    pred_upper: number[];
    method?: string;
  } | null>(null);
  const [predIntervalError, setPredIntervalError] = useState<string | null>(null);
  const [predIntervalLoading, setPredIntervalLoading] = useState(false);

  // Per-fold CV (walk-forward validation) state. Populated ONLY from genuine
  // backend fold-level metrics (leaderboard `cvTrajectory`) — never fabricated.
  // Per-fold series of the selected model, one per stored metric, and the
  // metric the view shows (null: the run's own fold metric).
  const [cvFoldSeries, setCvFoldSeries] = useState<Record<string, CvFoldBar[]>>({});
  const [cvFoldPreferredMetric, setCvFoldPreferredMetric] = useState<string | null>(null);
  const [cvFoldChosenMetric, setCvFoldChosenMetric] = useState<string | null>(null);
  const cvFoldMetric = activeCvFoldMetric(cvFoldSeries, cvFoldChosenMetric, cvFoldPreferredMetric);
  const cvFoldMetrics = cvFoldMetric ? cvFoldSeries[cvFoldMetric] : [];
  const cvFoldMetricLabel = cvFoldMetricName(cvFoldMetric ?? 'rmse');
  const [cvFoldLoading, setCvFoldLoading] = useState(false);
  const [cvFoldError, setCvFoldError] = useState<string | null>(null);
  // Groups of the selected (pooled) model that carry their own per-fold
  // series — a global fit reports CV per group, not for the pooled entry.
  const [cvFoldGroupsWithFolds, setCvFoldGroupsWithFolds] = useState<string[]>([]);
  // True when the selected group shows its model's pooled (all-groups) series.
  const [cvFoldPooled, setCvFoldPooled] = useState(false);
  // True when some model of the run has per-fold results (the run used CV).
  const [cvFoldRunHasFolds, setCvFoldRunHasFolds] = useState(false);

  // H-P1-52: on touch the common path (info, metrics, coefficients) opens first and
  // the secondary cards start closed, one tap each. Fine pointers keep everything open.
  const [expandedSections, setExpandedSections] = useState(() => {
    const touch =
      typeof window !== 'undefined' &&
      typeof window.matchMedia === 'function' &&
      window.matchMedia('(pointer: coarse)').matches;
    return {
      modelInfo: true,
      modelFormula: !touch,
      metrics: true,
      hyperparameters: !touch,
      coefficients: true,
      diagnostics: !touch,
      dynamicTable: !touch,
    };
  });

  // Filter choices, read from the run's own model rows.
  const filterOptions = useMemo(
    () => detailsFilterOptions(activeResult?.modelStats ?? []),
    [activeResult?.modelStats],
  );
  // A filter with fewer than two values to choose between is not shown.
  const filterVisibility = visibleDetailsFilters(filterOptions, {
    workflow: filterWorkflow,
    modelType: filterModelType,
    modelId: filterModelId,
    group: filterGroup,
  });

  const showFilterGrid = filterVisibility.any && filtersExpanded;

  // Filter options for dropdowns
  const workflowOptions = [
    { value: '', label: 'All Workflows' },
    ...filterOptions.workflows.map(w => ({ value: w, label: w })),
  ];

  const modelTypeOptions = [
    { value: '', label: 'All Model Types' },
    ...filterOptions.modelTypes.map(t => ({ value: t, label: t })),
  ];

  const modelIdOptions = [
    { value: '', label: 'All Model IDs' },
    ...filterOptions.modelIds.map(id => ({ value: id, label: id })),
  ];

  const groupOptions = [
    { value: '', label: 'All Groups' },
    ...filterOptions.groups.map(g => ({ value: g, label: g })),
  ];

  // Parse selected model key into model_id and group
  const { selectedModelId, selectedGroup } = useMemo(() => {
    const parsed = parseModelSelectionKey(selectedModelKey);
    return { selectedModelId: parsed.modelId, selectedGroup: parsed.group };
  }, [selectedModelKey]);

  // Get model stats from real data, filtered by current filter selections + global filters
  const modelStats = useMemo(() => {
    if (!activeResult) return [];

    // Apply global filters first
    const globalFiltered = globalFilters.filterStats(activeResult.modelStats);

    return globalFiltered.filter(m => {
      // Apply local workflow filter
      if (filterWorkflow && m.wflow_id !== filterWorkflow) return false;
      // Apply model type filter
      if (filterModelType && m.model !== filterModelType) return false;
      // Apply model ID filter
      if (filterModelId && m.model_id !== filterModelId) return false;
      // Apply group filter
      if (filterGroup && m.group !== filterGroup) return false;
      return true;
    });
  }, [activeResult, filterWorkflow, filterModelType, filterModelId, filterGroup, globalFilters]);

  // Selected model - find by both model_id and group
  const selectedModel = useMemo(() => {
    if (!selectedModelId) return null;
    // IMPORTANT: Only use exact match - no fallback to first model with same ID
    // This ensures we show the correct group's data
    return modelStats.find(m =>
      m.model_id === selectedModelId &&
      (selectedGroup ? m.group === selectedGroup : !m.group)
    ) || null;
  }, [modelStats, selectedModelId, selectedGroup]);

  // Get outputs for selected model (filter by model_id AND group if present, + global date range)
  const allOutputs = useMemo(() => {
    if (!activeResult || !selectedModelId) return [];
    const modelOutputs = activeResult.outputs.filter(o =>
      o.model_id === selectedModelId &&
      (selectedGroup ? o.group === selectedGroup : true)
    );
    // Apply global date range filter
    return globalFilters.filterOutputs(modelOutputs);
  }, [activeResult, selectedModelId, selectedGroup, globalFilters]);

  // Apply split filter to outputs
  const outputs = useMemo(() => {
    if (splitFilter === 'all') return allOutputs;
    return allOutputs.filter(o => o.split === splitFilter);
  }, [allOutputs, splitFilter]);

  // Whether the run has real panel groups (not just the global/ungrouped label).
  const isGroupedRun = useMemo(
    () => (activeResult?.modelStats ?? []).some((m) => !isUngroupedLabel(m.group)),
    [activeResult?.modelStats],
  );

  // How each model was fitted (global / pooled / nested), from its output rows.
  const fitKinds = useMemo(
    () => modelFitKinds(activeResult?.outputs ?? [], isGroupedRun),
    [activeResult?.outputs, isGroupedRun],
  );
  const selectedFitKind = fitKinds.get(selectedModelId);

  // Group shown in Model Information / the report for the selected entry.
  const selectedGroupLabel = selectedModel?.group
    ? selectedModel.group
    : isGroupedRun
      ? allGroupsLabel(selectedFitKind)
      : 'all';

  // A group of a pooled fit keeps only its holdout rows: the run labels the
  // training rows of that one model as a single ungrouped series.
  const pooledGroupWithoutTrainRows =
    !!selectedGroup && selectedFitKind === 'pooled' && (selectedModel?.n_obs_train ?? 0) === 0;

  // Coefficients for the selected model/group. A global (pooled) fit stores one
  // coefficient set for every group, so a group without its own rows shows the
  // pooled rows, badged "pooled · all groups".
  const { coefficients, coefficientsGroup } = useMemo(() => {
    if (!activeResult || !selectedModelId) return { coefficients: [], coefficientsGroup: null };
    const picked = selectModelCoefficients(
      activeResult.coefficients,
      selectedModelId,
      selectedGroup,
      isGroupedRun,
    );
    return { coefficients: picked.rows, coefficientsGroup: picked.groupLabel };
  }, [activeResult, selectedModelId, selectedGroup, isGroupedRun]);

  // Coefficient views of a group without its own fit show the pooled model's
  // rows: say so above the chart and the table.
  const pooledCoefficientsNote =
    coefficientsGroup === POOLED_COEFFICIENTS_LABEL ? (
      <div className="flex flex-wrap items-center gap-2 text-xs text-[var(--text-muted)]">
        <PooledBadge />
        <span>
          {selectedGroup
            ? `${selectedGroup} has no model of its own: these values come from the pooled model fitted on all groups.`
            : 'The pooled model fitted on all groups.'}
        </span>
      </div>
    ) : null;

  // Tree models report feature importances in the coefficient slot: no sign,
  // effect size, standard error or p-value.
  const coefficientsAreImportances = useMemo(
    () => isFeatureImportanceSet(coefficients, selectedModel?.model ?? coefficients[0]?.model),
    [coefficients, selectedModel?.model],
  );
  // Table rows: importances get their own `importance` field so the column is
  // keyed, sorted and announced as "importance", not "coefficient".
  const coefficientTableRows = useMemo<CoefficientRow[]>(
    () =>
      coefficientsAreImportances
        ? coefficients.map((c) => ({ ...c, importance: c.coefficient }))
        : coefficients,
    [coefficients, coefficientsAreImportances],
  );

  // Residual Diagnostics card. Two sets of rows, each labelled for what it is:
  // checks computed here from the residuals of the rows shown (they follow the
  // Split filter), and the tests the library stored for the training
  // residuals when the model was fitted. A statistic that is missing is a
  // dash; nothing is defaulted.
  const residualDiagnostics = useMemo(
    () => residualChecks(outputs.map((o) => o.residuals)),
    [outputs],
  );
  const computedDiagnostics = useMemo(
    () => computedDiagnosticRows(residualDiagnostics),
    [residualDiagnostics],
  );
  const storedDiagnostics = useMemo(
    () => (selectedModel ? storedDiagnosticRows(selectedModel) : []),
    [selectedModel],
  );
  const diagnosticsRows = diagnosticsRowsLabel(splitFilter, residualDiagnostics.n);
  const hasDiagnostics = computedDiagnostics.length > 0 || storedDiagnostics.length > 0;

  const selectedFeatureNames = useMemo(
    () =>
      flattenSelectedFeatures(
        activeResult?.selectedFeatures,
        selectedModel?.wflow_id,
        selectedGroup
      ),
    [activeResult?.selectedFeatures, selectedModel?.wflow_id, selectedGroup]
  );

  // Set initial selected model - use composite key
  useEffect(() => {
    if (modelStats.length > 0 && !selectedModelKey) {
      setSelectedModelKey(modelSelectionKey(modelStats[0]));
    }
  }, [modelStats, selectedModelKey, setSelectedModelKey]);

  // Reset selected model when filters change and current selection is no longer valid
  useEffect(() => {
    if (selectedModelKey && modelStats.length > 0) {
      const currentStillExists = modelStats.some(m => modelSelectionKey(m) === selectedModelKey);
      if (!currentStillExists) {
        setSelectedModelKey(modelSelectionKey(modelStats[0]));
      }
    }
  }, [modelStats, selectedModelKey, setSelectedModelKey]);

  // MD-2: Default to forecast view when outputs are available
  // Switch to coefficients only when outputs are empty AND current view requires outputs
  // Switch back to forecast when outputs become available and we're on the fallback view
  // Use allOutputs (unfiltered by split) to avoid flipping views when split filter changes
  useEffect(() => {
    // Nothing to decide while the run is still loading: a view restored from
    // the link or from the last visit must survive until the rows arrive.
    if (!hasRealData) return;
    if (allOutputs.length === 0 && ['forecast', 'residuals', 'residual_histogram', 'residual_qq', 'acf', 'scatter'].includes(analysisView)) {
      coefficientsByFallback.current = true;
      setAnalysisView('coefficients');
    } else if (allOutputs.length > 0 && analysisView === 'coefficients' && coefficientsByFallback.current) {
      coefficientsByFallback.current = false;
      setAnalysisView('forecast');
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [allOutputs.length, !!hasRealData]);

  // Fetch prediction interval data when toggle is enabled
  useEffect(() => {
    if (!showPredIntervals) {
      setPredIntervalData(null);
      return;
    }
    // BR1: prediction intervals are computed server-side; imported results have
    // no backend job, so skip the fetch (it would 404).
    if (!serverBacked(activeResult)) return;
    const jobId = activeResult?.jobId || activeResult?.id;
    if (!jobId || !selectedModelId) return;

    let cancelled = false;
    setPredIntervalLoading(true);

    // Task 4: constrain the prediction-interval fetch to the SINGLE active
    // group/series the rest of the tab is showing. Without a `group` filter the
    // backend concatenates every group's rows into one series, producing the
    // tangle of overlaid lines/bands. Also forward the active split (train/test)
    // so the band matches the visible forecast. The backend already filters on
    // both query params (results.py get_prediction_intervals).
    const params = new URLSearchParams();
    if (selectedGroup) params.set('group', selectedGroup);
    if (splitFilter !== 'all') params.set('split', splitFilter);
    const qs = params.toString();
    const url = `/results/${jobId}/prediction-intervals/${selectedModelId}${qs ? `?${qs}` : ''}`;

    setPredIntervalError(null);
    fetchApi(url)
      .then(data => {
        if (!cancelled) setPredIntervalData(data as { dates: string[]; pred: number[]; pred_lower: number[]; pred_upper: number[]; method?: string; });
      })
      .catch((err: unknown) => {
        if (!cancelled) {
          setPredIntervalData(null);
          const detail = err instanceof Error ? err.message : 'Could not load prediction interval data for this model.';
          setPredIntervalError(detail);
        }
      })
      .finally(() => {
        if (!cancelled) setPredIntervalLoading(false);
      });

    return () => { cancelled = true; };
  }, [showPredIntervals, activeResult?.jobId, activeResult?.id, selectedModelId, selectedGroup, splitFilter]);

  const cvFoldWflowId = selectedModel?.wflow_id ?? null;

  // Fetch genuine per-fold CV (walk-forward validation) metrics for the active
  // model. The leaderboard endpoint is the single source of REAL per-fold
  // series (`cvTrajectory`), populated from the executor's persisted
  // `cv_fold_metrics`. When a model has no genuine fold-level data the backend
  // returns `cvTrajectoryStatus: 'pending'` with a null trajectory, and we show
  // an explicit empty state rather than fabricating folds.
  useEffect(() => {
    if (analysisView !== 'cv_folds') return;
    // Per-fold series are computed server-side; imported (JSON) results have no
    // backend job, so skip the fetch (it would 404).
    if (!serverBacked(activeResult)) {
      setCvFoldSeries({});
      setCvFoldGroupsWithFolds([]);
      setCvFoldPooled(false);
      setCvFoldRunHasFolds(false);
      setCvFoldError(null);
      return;
    }
    const jobId = activeResult?.jobId || activeResult?.id;
    if (!jobId || !selectedModelId) return;

    let cancelled = false;
    setCvFoldLoading(true);
    setCvFoldError(null);

    // Prefer the rmse-based trajectory (cv_rmse base resolves to "rmse"); the
    // backend falls back to "rmse" regardless, so this is a stable request.
    apiClient.getLeaderboard(jobId, 'cv_rmse')
      .then((resp) => {
        if (cancelled) return;
        // Match on model_id, or on wflow_id for runs saved with
        // "<wflow> | <type>" CV ids; prefer the row with a real series.
        const { row, groupsWithFolds, pooled, runHasFolds } = pickCvFoldRow(resp.rows, {
          modelId: selectedModelId,
          wflowId: cvFoldWflowId,
          group: selectedGroup,
        });
        setCvFoldGroupsWithFolds(groupsWithFolds);
        setCvFoldPooled(pooled);
        setCvFoldRunHasFolds(runHasFolds);
        setCvFoldSeries(cvFoldSeriesByMetric(row));
        setCvFoldPreferredMetric(row?.cvTrajectoryMetric ?? null);
      })
      .catch((err) => {
        if (!cancelled) {
          const msg = err instanceof Error ? err.message : 'Failed to load CV fold metrics';
          setCvFoldError(msg);
          setCvFoldSeries({});
          setCvFoldGroupsWithFolds([]);
          setCvFoldPooled(false);
          setCvFoldRunHasFolds(false);
        }
      })
      .finally(() => {
        if (!cancelled) setCvFoldLoading(false);
      });

    return () => { cancelled = true; };
  }, [analysisView, activeResult?.jobId, activeResult?.id, selectedModelId, selectedGroup, cvFoldWflowId]);

  // Mark results as viewed for onboarding progress
  useEffect(() => {
    if (activeResult && modelStats.length > 0) {
      useOnboardingStore.getState().completeMilestone('results_viewed');
    }
  }, [activeResult, modelStats.length]);

  const toggleSection = (section: keyof typeof expandedSections) => {
    setExpandedSections(prev => ({ ...prev, [section]: !prev[section] }));
  };

  // Export All handler (Pass 17)
  const handleExportAll = () => {
    if (!selectedModel) return;

    // Combine all data into one comprehensive export
    const exportData: Array<Record<string, unknown>> = [];

    // Section 1: Model Information
    exportData.push({
      Section: 'Model Information',
      Workflow: selectedModel.wflow_id,
      Group: selectedGroupLabel,
      Model: selectedModel.model,
      'Model ID': selectedModel.model_id,
      Formula: selectedModel.formula || '',
    });

    // Section 2: Performance Metrics
    exportData.push({ Section: '--- Performance Metrics ---' });
    exportData.push({
      Section: 'Train Metrics',
      RMSE: selectedModel.train_rmse,
      MAE: selectedModel.train_mae,
      SMAPE: selectedModel.train_smape,
      'R\u00B2': selectedModel.train_rsq,
    });
    exportData.push({
      Section: 'Test Metrics',
      RMSE: selectedModel.test_rmse,
      MAE: selectedModel.test_mae,
      SMAPE: selectedModel.test_smape,
      'R\u00B2': selectedModel.test_rsq,
    });

    // Section 3: Diagnostics
    if (hasDiagnostics) {
      exportData.push({ Section: '--- Diagnostics ---' });
      if (computedDiagnostics.length > 0) {
        exportData.push({
          Section: `Residual checks computed in the dashboard (${diagnosticsRows})`,
          ...Object.fromEntries(computedDiagnostics.map((row) => [row.label, row.value])),
        });
      }
      if (storedDiagnostics.length > 0) {
        exportData.push({
          Section: 'Residual tests stored at fit (training residuals)',
          ...Object.fromEntries(storedDiagnostics.map((row) => [row.label, row.value])),
        });
      }
    }

    // Section 4: Coefficients
    if (coefficients.length > 0) {
      exportData.push({ Section: '--- Coefficients ---' });
      coefficients.forEach(c => {
        exportData.push({
          Section: 'Coefficient',
          Variable: c.variable,
          Coefficient: c.coefficient,
          'Std Error': c.std_error,
          'P-Value': c.p_value,
          VIF: c.vif,
        });
      });
    }

    // Section 5: Outputs (if available)
    if (outputs.length > 0) {
      exportData.push({ Section: '--- Outputs ---' });
      outputs.forEach(o => {
        exportData.push({
          Section: 'Output',
          Date: o.date ? (typeof o.date === 'string' ? o.date : outputTimestamp(o.date) ?? '') : '',
          Actuals: o.actuals,
          Fitted: o.fitted,
          Residuals: o.residuals,
          Split: o.split,
        });
      });
    }

    const timestamp = new Date().toISOString().split('T')[0];
    exportToCSV(exportData, `model_details_all_${selectedModelId}_${timestamp}`);
  };

  // MD-10: PDF export using browser print -- now captures Plotly charts as images
  const handleExportPDF = async () => {
    const printContent = printRef.current;
    if (!printContent) return;

    // Capture all visible Plotly charts as base64 PNG images
    const chartImages: { title: string; dataUrl: string }[] = [];
    try {
      const plotlyElements = printContent.querySelectorAll('.js-plotly-plot');
      // eslint-disable-next-line @typescript-eslint/no-explicit-any
      // react-plotly.js bundles plotly as an ES module — it is never assigned to
      // window.Plotly. Import it lazily here so chart capture always works.
      // eslint-disable-next-line @typescript-eslint/no-explicit-any
      let PlotlyLib = (window as any).Plotly;
      if (!PlotlyLib) {
        const mod = await import('plotly.js');
        PlotlyLib = (mod as { default?: unknown }).default ?? mod;
      }

      if (PlotlyLib && typeof PlotlyLib.toImage === 'function') {
        for (const el of Array.from(plotlyElements)) {
          try {
            // Extract the chart title from the layout if possible
            // eslint-disable-next-line @typescript-eslint/no-explicit-any
            const layout = (el as any)?._fullLayout;
            const chartTitle = layout?.title?.text || 'Chart';
            const dataUrl: string = await PlotlyLib.toImage(el, {
              format: 'png',
              width: 900,
              height: 450,
              scale: 2,
            });
            chartImages.push({ title: chartTitle, dataUrl });
          } catch {
            // Skip charts that fail to export
          }
        }
      }
    } catch {
      // If chart capture fails entirely, continue with text-only PDF
    }

    const printWindow = window.open('', '_blank');
    if (!printWindow) return;

    printWindow.document.write(`
      <!DOCTYPE html>
      <html>
      <head>
        <title>Model Details - ${selectedModelId || 'Report'}</title>
        <style>
          body { font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif; padding: 20px; color: #1e293b; }
          h1 { font-size: 20px; border-bottom: 2px solid #10b981; padding-bottom: 8px; }
          h2 { font-size: 16px; color: #374151; margin-top: 24px; }
          table { border-collapse: collapse; width: 100%; margin: 12px 0; }
          th, td { border: 1px solid #e2e8f0; padding: 6px 10px; text-align: left; font-size: 12px; }
          th { background: #f1f5f9; font-weight: 600; }
          .metric-card { display: inline-block; border: 1px solid #e2e8f0; border-radius: 6px; padding: 10px 14px; margin: 4px; min-width: 120px; }
          .metric-label { font-size: 11px; color: #64748b; }
          .metric-value { font-size: 18px; font-weight: 700; }
          .traffic-light { display: flex; align-items: center; gap: 8px; padding: 4px 0; }
          .dot { width: 10px; height: 10px; border-radius: 50%; display: inline-block; }
          .pass { background: #10b981; }
          .warning { background: #f59e0b; }
          .fail { background: #ef4444; }
          .none { background: #94a3b8; }
          .mono { font-family: 'SF Mono', 'Fira Code', monospace; }
          .chart-image { width: 100%; max-width: 850px; margin: 12px auto; display: block; border: 1px solid #e2e8f0; border-radius: 6px; }
          .chart-section { page-break-inside: avoid; margin: 16px 0; }
          .print-action { text-align: center; margin: 24px 0; }
          .print-action button { padding: 10px 24px; background: #10b981; color: #fff; border: none; border-radius: 6px; font-size: 15px; cursor: pointer; }
          .print-action button:hover { background: #059669; }
          @media print { body { padding: 0; } .chart-section { page-break-inside: avoid; } .print-action { display: none !important; } }
        </style>
      </head>
      <body>
        <h1>Model Details Report</h1>
        <p style="color:#64748b;font-size:12px;">Generated: ${new Date().toLocaleString()}</p>
    `);

    // Model Info
    if (selectedModel) {
      printWindow.document.write(`
        <h2>Model Information</h2>
        <table>
          <tr><th>Workflow</th><td>${selectedModel.wflow_id}</td></tr>
          <tr><th>Group</th><td>${selectedGroupLabel}</td></tr>
          <tr><th>Model Type</th><td>${selectedModel.model}</td></tr>
          <tr><th>Model ID</th><td>${selectedModel.model_id}</td></tr>
          ${selectedModel.formula ? `<tr><th>Formula</th><td class="mono">${selectedModel.formula}</td></tr>` : ''}
        </table>
      `);

      // Metrics
      printWindow.document.write(`
        <h2>Performance Metrics</h2>
        <table>
          <tr><th>Metric</th><th>Train</th><th>Test</th></tr>
          <tr><td>RMSE</td><td>${kpi('rmse', selectedModel.train_rmse)}</td><td>${kpi('rmse', selectedModel.test_rmse)}</td></tr>
          <tr><td>MAE</td><td>${kpi('mae', selectedModel.train_mae)}</td><td>${kpi('mae', selectedModel.test_mae)}</td></tr>
          <tr><td>SMAPE</td><td>${kpi('smape', selectedModel.train_smape)}</td><td>${kpi('smape', selectedModel.test_smape)}</td></tr>
          <tr><td>R\u00B2</td><td>${kpi('rsq', selectedModel.train_rsq)}</td><td>${kpi('rsq', selectedModel.test_rsq)}</td></tr>
        </table>
      `);
    }

    // Diagnostics
    if (hasDiagnostics) {
      const line = (row: { status: CheckStatus; label: string; value: string }) =>
        `<div class="traffic-light"><span class="dot ${row.status}"></span> ${row.label}: ${row.value}</div>`;
      printWindow.document.write(`
        <h2>Residual Diagnostics</h2>
        ${computedDiagnostics.length > 0 ? `<h3>Computed in the dashboard (${diagnosticsRows})</h3><div>${computedDiagnostics.map(line).join('')}</div>` : ''}
        ${storedDiagnostics.length > 0 ? `<h3>Stored at fit (training residuals)</h3><div>${storedDiagnostics.map(line).join('')}</div>` : ''}
      `);
    }

    // Coefficients
    if (coefficients.length > 0) {
      printWindow.document.write(`
        <h2>Model Coefficients</h2>
        <table>
          <tr><th>Variable</th><th>${coefficientsAreImportances ? 'Importance' : 'Coefficient'}</th><th>Std Error</th><th>P-Value</th><th>VIF</th></tr>
          ${coefficients.map(c => {
            const cells = coefficientReportCells(c, coefficientsAreImportances);
            return `
            <tr>
              <td>${cells.variable}</td>
              <td class="mono">${cells.value}</td>
              <td class="mono">${cells.stdError}</td>
              <td class="mono">${cells.pValue}</td>
              <td class="mono">${cells.vif}</td>
            </tr>
          `;
          }).join('')}
        </table>
      `);
    }

    // Charts (captured as PNG images)
    if (chartImages.length > 0) {
      printWindow.document.write(`<h2>Visualizations</h2>`);
      for (const chart of chartImages) {
        printWindow.document.write(`
          <div class="chart-section">
            <h3 style="font-size:13px;color:#374151;margin:12px 0 6px;">${chart.title}</h3>
            <img class="chart-image" src="${chart.dataUrl}" alt="${chart.title}" />
          </div>
        `);
      }
    }

    printWindow.document.write(`
      <div class="print-action">
        <button onclick="window.print()">Download as PDF</button>
      </div>
    </body></html>`);
    printWindow.document.close();

    // Wait for images to render then trigger print
    const allImages = printWindow.document.querySelectorAll('img');
    if (allImages.length > 0) {
      let loadedCount = 0;
      const triggerPrint = () => {
        loadedCount++;
        if (loadedCount >= allImages.length) {
          setTimeout(() => printWindow.print(), 200);
        }
      };
      allImages.forEach(img => {
        if (img.complete) {
          triggerPrint();
        } else {
          img.addEventListener('load', triggerPrint);
          img.addEventListener('error', triggerPrint);
        }
      });
      // Safety timeout in case events don't fire
      setTimeout(() => printWindow.print(), 3000);
    } else {
      setTimeout(() => printWindow.print(), 300);
    }
  };

  // Model selector options - use composite key for unique identification.
  // In a grouped run the ungrouped entry is the pooled (global) model fitted
  // on every group, so it says so.
  const modelOptions = modelSelectionOptions(modelStats, isGroupedRun, fitKinds);

  // Chart colors: resolved palette tokens (Plotly cannot parse CSS var()).
  const themeColors = getPlotThemeColors(isDark);
  const colors = {
    background: themeColors.background,
    paper: themeColors.paper,
    text: themeColors.text,
    grid: themeColors.grid,
    legendBg: themeColors.legendBg,
    actual: themeColors.actual,
    fitted: '#10b981',
    residual: '#3b82f6',
  };
  // Inline chart text size and the shared modebar (zoom / pan / reset).
  const CHART_FONT_SIZE = 12;
  const chartConfig = plotConfig();

  // Helper to create header with tooltip
  const HeaderWithTooltip = ({ label, tooltipKey }: { label: string; tooltipKey: string }) => {
    const def = COEFFICIENT_DEFINITIONS[tooltipKey];
    return (
      <div className="flex items-center gap-1">
        <span>{label}</span>
        {def && (
          <Tooltip
            content={
              <div className="space-y-1.5">
                <div className="font-medium">{def.term}</div>
                <div className="text-xs opacity-90">{def.description}</div>
                {def.interpretation && (
                  <div className="text-xs text-[var(--accent-text)]">{def.interpretation}</div>
                )}
                {def.goodRange && (
                  <div className="text-xs text-[var(--info-text)]">{def.goodRange}</div>
                )}
              </div>
            }
            position="top"
            maxWidth={280}
          >
            <HelpCircle className="w-3 h-3 text-[var(--text-muted)] hover:text-[var(--text-secondary)] cursor-help" />
          </Tooltip>
        )}
      </div>
    );
  };

  const showSignColumns = coefficients.some(
    (row) => row.expected_sign === -1 || row.expected_sign === 0 || row.expected_sign === 1,
  );

  // MD-9: Coefficient columns for DataTable - full width layout
  // Long predictor names (brent_cracking_nw_europe) wrap instead of pushing
  // the value column out of a phone-width card.
  const variableColumn: Column<CoefficientRow> = {
    key: 'variable',
    header: 'Variable',
    sortable: true,
    className: '[overflow-wrap:anywhere]',
  };
  const coefficientValueColumns: Column<CoefficientRow>[] = [
    variableColumn,
    {
      key: coefficientsAreImportances ? 'importance' : 'coefficient',
      header: coefficientsAreImportances
        ? <HeaderWithTooltip label="Importance" tooltipKey="importance" />
        : <HeaderWithTooltip label="Coef" tooltipKey="coefficient" />,
      label: coefficientsAreImportances ? 'Importance' : 'Coef',
      sortable: true,
      align: 'right',
      render: (value) => {
        if (value === null || value === undefined) return <span className="text-[var(--text-muted)]">—</span>;
        return <span className="font-mono">{formatMetric(value as number, 4)}</span>;
      },
    },
  ];
  // Inference columns: hidden for feature importances (no std error, p-value or VIF).
  const coefficientInferenceColumns: Column<CoefficientRow>[] = [
    {
      key: 'std_error',
      header: <HeaderWithTooltip label="Std Err" tooltipKey="std_error" />,
      label: 'Std Err',
      sortable: true,
      align: 'right',
      render: (value) => {
        if (value === null || value === undefined) return <span className="text-[var(--text-muted)]">—</span>;
        return <span className="font-mono text-[var(--text-muted)]">{formatMetric(value as number, 4)}</span>;
      },
    },
    {
      key: 'p_value',
      header: <HeaderWithTooltip label="P-Val" tooltipKey="p_value" />,
      label: 'P-Val',
      sortable: true,
      align: 'right',
      render: (value) => {
        if (typeof value !== 'number' || !Number.isFinite(value)) {
          return <span className="text-[var(--text-muted)]">—</span>;
        }
        // Palette status tokens: AA contrast as text on every theme.
        const tone =
          value < 0.05
            ? 'text-[var(--success-text)]'
            : value < 0.1
              ? 'text-[var(--warning-text)]'
              : 'text-[var(--destructive-text)]';
        return <span className={`font-mono ${tone}`}>{formatPValueCell(value)}</span>;
      },
    },
    {
      key: 'vif',
      header: <HeaderWithTooltip label="VIF" tooltipKey="vif" />,
      label: 'VIF',
      sortable: true,
      align: 'right',
      render: (value) => {
        const vif = value as number | undefined;
        if (vif === undefined || vif === null) return <span className="text-[var(--text-muted)]">—</span>;
        // H5: bucket into ok / warn (>10) / critical (>30) and style the cell.
        const severity = classifyVif(vif);
        const vifDisplay = isFinite(vif) ? formatMetric(vif, 2) : '∞';
        const cellClass =
          severity === 'critical'
            ? 'font-mono inline-block px-1.5 py-0.5 rounded bg-[color-mix(in_srgb,var(--destructive)_15%,transparent)] text-[var(--destructive-text)] font-medium'
            : severity === 'warn'
              ? 'font-mono inline-block px-1.5 py-0.5 rounded bg-[color-mix(in_srgb,var(--warning)_15%,transparent)] text-[var(--warning-text)]'
              : 'font-mono text-[var(--success-text)]';
        const tooltipText =
          severity !== 'ok'
            ? `VIF ${vifDisplay} — multicollinearity detected. Consider step_vif(threshold=10) or step_corr in the recipe.`
            : undefined;
        return (
          <span className={cellClass} title={tooltipText} data-severity={severity}>
            {vifDisplay}
          </span>
        );
      },
    },
  ];
  const coefficientSignColumns: Column<CoefficientRow>[] = [
    ...(showSignColumns
      ? ([
          {
            key: 'expected_sign',
            header: 'Expected sign',
            sortable: true,
            align: 'right' as const,
            render: (value: unknown) =>
              value === -1 || value === 0 || value === 1 ? (
                <span className="font-mono">{value}</span>
              ) : (
                <span className="text-[var(--text-muted)]">—</span>
              ),
          },
          {
            key: 'sign_consistent',
            header: 'Sign ok',
            sortable: true,
            align: 'right' as const,
            render: (value: unknown) => {
              if (value !== true && value !== false) {
                return <span className="text-[var(--text-muted)]">—</span>;
              }
              return (
                <span className={value ? 'text-[var(--success-text)]' : 'text-[var(--destructive-text)]'}>
                  {value ? 'yes' : 'no'}
                </span>
              );
            },
          },
        ] satisfies Column<CoefficientRow>[])
      : []),
  ];
  const coefficientColumns: Column<CoefficientRow>[] = [
    ...coefficientValueColumns,
    ...(coefficientsAreImportances ? [] : coefficientInferenceColumns),
    ...coefficientSignColumns,
  ];

  // Task 2: minimal column set for the "Coefficients Table" view — variable +
  // coefficient WEIGHT only (no std_error / p_value / VIF), as requested. The
  // weight column is sortable and uses tabular-nums for legible alignment.
  const coefficientWeightColumns: Column<CoefficientRow>[] = [
    variableColumn,
    {
      key: coefficientsAreImportances ? 'importance' : 'coefficient',
      header: coefficientsAreImportances
        ? <HeaderWithTooltip label="Importance" tooltipKey="importance" />
        : <HeaderWithTooltip label="Weight" tooltipKey="coefficient" />,
      label: coefficientsAreImportances ? 'Importance' : 'Weight',
      sortable: true,
      align: 'right',
      render: (value) => {
        if (value === null || value === undefined) {
          return <span className="text-[var(--text-muted)]">—</span>;
        }
        const coef = value as number;
        return (
          <span
            className={`font-mono tabular-nums ${
              coef >= 0 ? 'text-[var(--success-text)]' : 'text-[var(--destructive-text)]'
            }`}
          >
            {formatMetric(coef, 4)}
          </span>
        );
      },
    },
  ];

  // Traffic Light Component with optional tooltip
  const TrafficLight = ({ status, label, value, tooltipKey }: { status: CheckStatus; label: string; value?: string; tooltipKey?: string }) => {
    // 'none' carries no verdict (a count, or a statistic the run did not store).
    const Icon = status === 'pass' ? CheckCircle : status === 'warning' ? AlertTriangle : status === 'fail' ? XCircle : Info;
    const def = tooltipKey ? DIAGNOSTIC_DEFINITIONS[tooltipKey] : null;
    return (
      <div className="flex items-center justify-between py-2 px-3 rounded-lg bg-[var(--bg-tertiary)]">
        <div className="flex items-center gap-2">
          <Icon className="w-5 h-5" style={{ color: getTrafficLightColor(status) }} />
          <span className="text-sm">{label}</span>
          {def && (
            <Tooltip
              content={
                <div className="space-y-1.5">
                  <div className="font-medium">{def.term}</div>
                  <div className="text-xs opacity-90">{def.description}</div>
                  {def.interpretation && (
                    <div className="text-xs text-[var(--accent-text)]">{def.interpretation}</div>
                  )}
                  {def.goodRange && (
                    <div className="text-xs text-[var(--info-text)]">{def.goodRange}</div>
                  )}
                </div>
              }
              position="right"
              maxWidth={280}
            >
              <HelpCircle className="w-3.5 h-3.5 text-[var(--text-muted)] hover:text-[var(--text-secondary)] cursor-help" />
            </Tooltip>
          )}
        </div>
        {value && <span className="text-xs font-mono text-[var(--text-muted)] whitespace-nowrap ml-2">{value}</span>}
      </div>
    );
  };

  // MD-3: Aggregated outputs for charts
  const aggregatedOutputs = useMemo(() => {
    if (aggregation === 'D') {
      // Daily = raw data, just sort
      return [...outputs].sort((a, b) => {
        if (!a.date || !b.date) return 0;
        return new Date(a.date).getTime() - new Date(b.date).getTime();
      });
    }
    return aggregateOutputs(outputs, aggregation);
  }, [outputs, aggregation]);

  // Render analysis view content
  const renderAnalysisContent = () => {
    // Views that don't require output data
    const noOutputViews: AnalysisView[] = ['cv_folds', 'coefficients', 'coefficients_table'];
    if (outputs.length === 0 && !noOutputViews.includes(analysisView)) {
      return (
        <div className="flex flex-col items-center justify-center py-12 text-[var(--text-muted)]">
          <AlertCircle className="w-12 h-12 mb-4 opacity-50" />
          <div className="text-center space-y-2">
            <p className="text-sm font-medium">No output data available for this model</p>
            <p className="text-xs max-w-md">
              This model was trained with grouped cross-validation (fit_nested_resamples),
              which doesn't save individual predictions. Metrics and statistics are still
              available in the Performance Metrics and Coefficients sections.
            </p>
          </div>
        </div>
      );
    }

    const semanticNegative = getPlotlySemanticColors().negative;

    // MD-3: Use aggregated data for charts
    const chartData = aggregation === 'D'
      ? aggregatedOutputs.map(o => ({
          x: (o as { date?: Date | string }).date ? outputTimestamp((o as { date?: Date | string }).date) ?? '' : '',
          actuals: (o as { actuals: number }).actuals,
          fitted: (o as { fitted: number }).fitted,
          residuals: (o as { residuals: number }).residuals,
          date: (o as { date?: Date | string }).date,
          split: (o as { split?: string }).split,
        }))
      : (aggregatedOutputs as Array<{ period: string; date: Date | null; actuals: number; fitted: number; residuals: number; split?: string }>).map(o => ({
          x: o.period,
          actuals: o.actuals,
          fitted: o.fitted,
          residuals: o.residuals,
          date: o.date,
          split: o.split,
        }));

    const sortedOutputs = [...outputs].sort((a, b) => {
      if (!a.date || !b.date) return 0;
      return new Date(a.date).getTime() - new Date(b.date).getTime();
    });

    switch (analysisView) {
      case 'forecast': {
        // B3 / MD-D: render the SHARED <ForecastActualsChart> — the exact same
        // component Model Comparison and the Reports tile use. `chartData`
        // carries the (possibly aggregated) single-model series; map it to the
        // OutputRow shape the shared chart consumes.
        const forecastRows: OutputRow[] = chartData.map((o) => ({
          date: o.date ?? o.x,
          actuals: o.actuals,
          fitted: o.fitted,
          residuals: o.residuals,
          model_id: selectedModelId,
          model: selectedModel?.model ?? selectedModelId,
          wflow_id: selectedModel?.wflow_id ?? '',
          split: (o.split as OutputRow['split']) ?? 'train',
        }));

        return (
          <div className="space-y-4">
            {/* Prediction Interval Toggle */}
            <div className="flex items-center gap-3">
              <label className="form-switch-hit flex items-center gap-1.5 text-xs text-[var(--text-muted)] cursor-pointer">
                <input
                  type="checkbox"
                  checked={showPredIntervals}
                  onChange={(e) => setShowPredIntervals(e.target.checked)}
                  className="rounded border-[var(--border)]"
                />
                Show Prediction Intervals
              </label>
              {predIntervalLoading && (
                <Loader2 className="w-3.5 h-3.5 animate-spin text-[var(--accent-text)]" />
              )}
            </div>

            {pooledGroupWithoutTrainRows && (
              <p className="text-xs text-[var(--text-muted)]" data-testid="pooled-holdout-rows-note">
                Only {selectedGroup}'s holdout rows are drawn: this run records the training rows of
                the pooled model as one series, not per group.
              </p>
            )}

            <ForecastActualsChart
              outputs={forecastRows}
              selectedModels={[selectedModelId]}
              isDark={isDark}
              height={500}
              title="Forecast vs Actuals"
            />

            {/* Prediction Interval Bands (shown when toggled and data available) */}
            {showPredIntervals && predIntervalData && (
              <p className="text-xs text-[var(--text-muted)]">
                {predIntervalData.method === 'residual_based'
                  ? 'Band width is one residual standard deviation at every point. It is not a conformal interval and it is not a coverage claim.'
                  : predIntervalData.method === 'conformal'
                    ? 'Conformal interval from the stored predictions.'
                    : `Interval method: ${predIntervalData.method || 'unspecified'}.`}
              </p>
            )}
            {showPredIntervals && predIntervalData && (
              <PredictionIntervalBands
                dates={predIntervalData.dates}
                pred={predIntervalData.pred}
                predLower={predIntervalData.pred_lower}
                predUpper={predIntervalData.pred_upper}
                title={selectedGroup ? `Prediction Intervals — ${selectedGroup}` : 'Prediction Intervals'}
                height={350}
              />
            )}
            {showPredIntervals && !predIntervalLoading && !predIntervalData && (
              <div className="text-center py-6 text-[var(--text-muted)] text-sm">
                <Info className="w-5 h-5 mx-auto mb-2 opacity-50" />
                {predIntervalError || 'No prediction interval data available.'}
              </div>
            )}
          </div>
        );
      }

      case 'residuals': {
        // The same points as the QQ Plot view: standardised residuals against
        // normal quantiles, with the y = x line they follow when normal.
        const panelQQ = normalQQPoints(sortedOutputs.map((o) => o.residuals));
        const panelQQMin = panelQQ.theoretical.length > 0 ? panelQQ.theoretical[0] - 0.5 : -1;
        const panelQQMax =
          panelQQ.theoretical.length > 0
            ? panelQQ.theoretical[panelQQ.theoretical.length - 1] + 0.5
            : 1;
        return (
          <div className="ipad-portrait-stack ipad-landscape-bleed grid grid-cols-1 md:grid-cols-2 gap-4">
            {/* Residuals vs Fitted */}
            <div className="ipad-portrait-full min-w-0">
            <Plot
              data={[{
                x: chartData.map(o => o.fitted),
                y: chartData.map(o => o.residuals),
                type: 'scatter',
                mode: 'markers',
                marker: { color: colors.residual, size: 6 },
              }]}
              layout={{
                title: titleBelowModebar('Residuals vs Fitted', { size: 14 }),
                paper_bgcolor: colors.paper,
                plot_bgcolor: colors.background,
                font: { color: colors.text, size: CHART_FONT_SIZE },
                xaxis: { title: { text: 'Fitted' }, gridcolor: colors.grid },
                yaxis: { title: { text: 'Residuals' }, gridcolor: colors.grid, zeroline: true, zerolinecolor: semanticNegative },
                margin: { t: MODEBAR_TITLE_MARGIN_TOP, b: 50, l: 50, r: 20 },
                height: 340,
                showlegend: false,
              }}
              config={chartConfig}
              style={{ width: '100%' }}
            />
            </div>
            {/* Residuals over time */}
            <div className="ipad-portrait-full min-w-0">
            <Plot
              data={[{
                x: chartData.map(o => o.x),
                y: chartData.map(o => o.residuals),
                type: 'scatter',
                mode: 'lines+markers',
                line: { color: colors.residual },
                marker: { size: 4 },
              }]}
              layout={{
                title: titleBelowModebar('Residuals Over Time', { size: 14 }),
                paper_bgcolor: colors.paper,
                plot_bgcolor: colors.background,
                font: { color: colors.text, size: CHART_FONT_SIZE },
                xaxis: { title: { text: aggregation === 'D' ? 'Date' : 'Period' }, gridcolor: colors.grid },
                yaxis: { title: { text: 'Residuals' }, gridcolor: colors.grid, zeroline: true, zerolinecolor: semanticNegative },
                margin: { t: MODEBAR_TITLE_MARGIN_TOP, b: 50, l: 50, r: 20 },
                height: 340,
                showlegend: false,
              }}
              config={chartConfig}
              style={{ width: '100%' }}
            />
            </div>
            {/* Histogram */}
            <div className="ipad-portrait-full min-w-0">
            <Plot
              data={[{
                x: sortedOutputs.map(o => o.residuals),
                type: 'histogram',
                nbinsx: 20,
                marker: { color: colors.residual },
              }]}
              layout={{
                title: titleBelowModebar('Residual Distribution', { size: 14 }),
                paper_bgcolor: colors.paper,
                plot_bgcolor: colors.background,
                font: { color: colors.text, size: CHART_FONT_SIZE },
                xaxis: { title: { text: 'Residuals' }, gridcolor: colors.grid },
                yaxis: { title: { text: 'Count' }, gridcolor: colors.grid },
                margin: { t: MODEBAR_TITLE_MARGIN_TOP, b: 50, l: 50, r: 20 },
                height: 340,
                showlegend: false,
              }}
              config={chartConfig}
              style={{ width: '100%' }}
            />
            </div>
            {/* Normal Q-Q */}
            <div className="ipad-portrait-full min-w-0">
            <Plot
              data={[
                {
                  x: panelQQ.theoretical,
                  y: panelQQ.standardized,
                  type: 'scatter',
                  mode: 'markers',
                  marker: { color: colors.residual, size: 6 },
                  name: 'Residuals',
                  hovertemplate: 'Theoretical: %{x:.3f}<br>Sample: %{y:.3f}<extra></extra>',
                },
                {
                  x: [panelQQMin, panelQQMax],
                  y: [panelQQMin, panelQQMax],
                  type: 'scatter',
                  mode: 'lines',
                  line: { color: semanticNegative, width: 2, dash: 'dash' },
                  name: 'Reference (y = x)',
                  hoverinfo: 'skip',
                },
              ]}
              layout={{
                title: titleBelowModebar('Normal Q-Q', { size: 14 }),
                paper_bgcolor: colors.paper,
                plot_bgcolor: colors.background,
                font: { color: colors.text, size: CHART_FONT_SIZE },
                xaxis: { title: { text: 'Theoretical Quantiles' }, gridcolor: colors.grid },
                yaxis: { title: { text: 'Sample Quantiles (Standardized)' }, gridcolor: colors.grid },
                margin: { t: MODEBAR_TITLE_MARGIN_TOP, b: 50, l: 50, r: 20 },
                height: 340,
                showlegend: false,
              }}
              config={chartConfig}
              style={{ width: '100%' }}
            />
            </div>
          </div>
        );
      }

      case 'acf':
        // MD-4: Use the ACFPACFPlot component that includes both ACF and PACF
        return (
          <ACFPACFPlot
            outputs={outputs}
            modelId={selectedModelId}
            isDark={isDark}
            height={300}
          />
        );

      case 'cv_folds': {
        // Walk-forward / cross-validation per-fold validation metrics. Rendered
        // ONLY from genuine backend fold-level series (leaderboard
        // `cvTrajectory`); no fabricated folds. Imported (JSON) results have no
        // backend job, so the fold series cannot be recomputed.
        if (!serverBacked(activeResult)) {
          return <ImportedFeatureNotice feature="Cross-validation folds" />;
        }
        if (cvFoldLoading) {
          return (
            <div className="flex flex-col items-center justify-center py-12 text-[var(--text-muted)]">
              <Loader2 className="w-8 h-8 mb-3 animate-spin text-[var(--accent-text)]" />
              <p className="text-sm">Loading per-fold validation metrics…</p>
            </div>
          );
        }
        if (cvFoldError) {
          return (
            <div className="flex flex-col items-center justify-center py-12 text-[var(--text-muted)]">
              <AlertCircle className="w-10 h-10 mb-3 text-[var(--warning)]" />
              <p className="text-sm font-medium text-[var(--warning-text)] mb-1">
                Could not load CV fold metrics
              </p>
              <p className="text-xs max-w-md text-center">{cvFoldError}</p>
            </div>
          );
        }
        if (cvFoldMetrics.length === 0 && cvFoldGroupsWithFolds.length > 0) {
          return (
            <div className="flex flex-col items-center justify-center py-12 text-[var(--text-muted)]">
              <Info className="w-10 h-10 mb-3 opacity-50" />
              <p className="text-sm font-medium mb-1">
                Per-fold CV for this global model is reported per group: pick a group in Selected Model.
              </p>
              <p className="text-xs max-w-md text-center">
                Groups with per-fold results: {cvFoldGroupsWithFolds.join(', ')}.
              </p>
            </div>
          );
        }
        if (cvFoldMetrics.length === 0) {
          return (
            <div className="flex flex-col items-center justify-center py-12 text-[var(--text-muted)]">
              <Info className="w-10 h-10 mb-3 opacity-50" />
              <p className="text-sm font-medium mb-1">No cross-validation folds for this model</p>
              <p className="text-xs max-w-md text-center">
                {cvFoldRunHasFolds
                  ? 'This run has per-fold validation results, but none were saved for this ' +
                    (selectedGroup ? `model and group (${selectedGroup}).` : 'model.') +
                    ' Its fold fits may have failed: check the run warnings.'
                  : 'Per-fold validation metrics appear here only when the run used ' +
                    'walk-forward time-series CV (or tuning resamples) that produced ' +
                    'genuine fold-level results. Enable walk-forward validation in the ' +
                    'Train/Test Split panel, or run hyperparameter tuning, to populate ' +
                    'this view.'}
              </p>
            </div>
          );
        }
        // The pooled badge above names the scope; the title keeps a group's own name.
        const cvFoldScope = cvFoldPooled ? undefined : selectedGroup;
        return (
          <div className="space-y-3">
            {cvFoldPooled && (
              <PooledBadge title="One model was fitted on every group, so its folds score all groups together" />
            )}
            {Object.keys(cvFoldSeries).length > 1 && (
              <div className="flex items-center gap-2">
                <label
                  htmlFor="cv-fold-metric"
                  className="text-xs font-medium text-[var(--text-muted)]"
                >
                  Metric
                </label>
                <div className="min-w-[140px]">
                  <Select
                    id="cv-fold-metric"
                    aria-label="Fold metric"
                    options={Object.keys(cvFoldSeries).map((m) => ({
                      value: m,
                      label: cvFoldMetricName(m),
                    }))}
                    value={cvFoldMetric ?? ''}
                    onChange={(value) => setCvFoldChosenMetric(value || null)}
                  />
                </div>
              </div>
            )}
            <p className="text-xs text-[var(--text-muted)]">
              Per-fold validation {cvFoldMetricLabel} across{' '}
              {cvFoldMetrics.length} fold
              {cvFoldMetrics.length === 1 ? '' : 's'}, each scored on rows the fold's model was
              not fitted on.
              {cvFoldPooled && selectedGroup
                ? ` ${selectedGroup} has no folds of its own: one model was fitted on all groups, so each fold scores every group together.`
                : ''}{' '}
              Similar values across folds point to a stable model.
            </p>
            <CVFoldChart
              foldMetrics={cvFoldMetrics}
              foldMetricLabel={cvFoldMetricLabel}
              title={
                cvFoldScope
                  ? `Per-Fold Validation ${cvFoldMetricLabel} — ${cvFoldScope}`
                  : `Per-Fold Validation ${cvFoldMetricLabel}`
              }
              height={420}
            />
          </div>
        );
      }

      case 'scatter': {
        // The scatter explorer shared with Data Exploration: fitted against
        // actuals by default, coloured by year, with the perfect-fit line.
        const scatterSplits = [
          ...(sortedOutputs.some((o) => o.date) ? FIT_SCATTER_DATE_SPLITS : []),
          FIT_SCATTER_SPLIT,
          ...(new Set(sortedOutputs.map((o) => o.group).filter(Boolean)).size > 1 ? [FIT_SCATTER_GROUP] : []),
        ];
        return (
          <ScatterExplorer
            rows={sortedOutputs as unknown as Record<string, unknown>[]}
            columns={FIT_SCATTER_COLUMNS}
            defaultX="fitted"
            defaultY="actuals"
            splits={scatterSplits}
            defaultColorBy="__year__"
            identityLine={FIT_SCATTER_IDENTITY}
            plotConfig={chartConfig}
            layout={{
              title: titleBelowModebar('Actual vs Fitted', { size: 14 }),
              font: { size: CHART_FONT_SIZE },
              margin: { t: MODEBAR_TITLE_MARGIN_TOP, b: 50, l: 60, r: 20 },
            }}
          />
        );
      }

      case 'coefficients':
        if (coefficients.length === 0) {
          return (
            <div className="flex flex-col items-center justify-center py-12 text-[var(--text-muted)]">
              <AlertCircle className="w-12 h-12 mb-4 opacity-50" />
              <div className="text-center space-y-2">
                <p className="text-sm font-medium">No coefficient data available for this model</p>
                <p className="text-xs max-w-md">
                  Coefficient data is only available for models with linear components.
                  Check the Model Coefficients section in the left panel if available.
                </p>
              </div>
            </div>
          );
        }
        // CD-9: a coefficient FOREST plot (point + CI whisker) is the correct
        // inference chart — it uses the std_error / CI already in the data,
        // unlike the old |coef| bar. Significance is colour-coded off p-value.
        return (
          <div className="min-w-0 space-y-2">
            {pooledCoefficientsNote}
            <CoefficientForestPlot
              coefficients={coefficients}
              isDark={isDark}
              height={Math.max(320, coefficients.length * 26)}
              kind={coefficientsAreImportances ? 'importance' : 'coefficient'}
              title={coefficientsAreImportances ? 'Feature importance' : 'Coefficients (point + 95% CI)'}
            />
          </div>
        );

      // Task 2: a clean, readable TABLE of variables + coefficient weights only.
      // Sources the same coefficient rows the "Coefficients" chart uses; keeps
      // just variable + coefficient (the user asked for weights only), sortable
      // by weight via the DataTable header.
      case 'coefficients_table': {
        if (coefficients.length === 0) {
          return (
            <div className="flex flex-col items-center justify-center py-12 text-[var(--text-muted)]">
              <AlertCircle className="w-12 h-12 mb-4 opacity-50" />
              <div className="text-center space-y-2">
                <p className="text-sm font-medium">No coefficient data available for this model</p>
                <p className="text-xs max-w-md">
                  Coefficient weights are only available for models with linear components.
                </p>
              </div>
            </div>
          );
        }
        return (
          <div className="space-y-2">
            {pooledCoefficientsNote}
            <p className="text-xs text-[var(--text-muted)]">
              {coefficientsAreImportances
                ? 'Model variables and their feature importances. Click the '
                : 'Model variables and their coefficient weights. Click the '}
              <span className="font-medium text-[var(--text-secondary)]">
                {coefficientsAreImportances ? 'Importance' : 'Weight'}
              </span>{' '}
              header to sort.
            </p>
            <DataTable
              columns={coefficientWeightColumns}
              data={coefficientTableRows}
              keyField="variable"
              compact
              maxHeight="480px"
              stickyHeader
            />
          </div>
        );
      }

      // Task 5: Residual Histogram (standalone full-size)
      case 'residual_histogram': {
        const residuals = sortedOutputs.map(o => o.residuals).filter((r) => Number.isFinite(r));
        const n = residuals.length;
        // CD-2: guard the empty case so Math.min(...[]) can't yield Infinity.
        if (n === 0) {
          return <ChartEmptyState message="No residuals to plot" height={400} />;
        }
        const mean = residuals.reduce((a, b) => a + b, 0) / n;
        const std = Math.sqrt(residuals.reduce((sum, r) => sum + Math.pow(r - mean, 2), 0) / n);

        // Generate normal curve overlay
        const minRes = Math.min(...residuals);
        const maxRes = Math.max(...residuals);
        const range = maxRes - minRes;
        const nPoints = 100;
        const normalX: number[] = [];
        const normalY: number[] = [];
        for (let i = 0; i < nPoints; i++) {
          const x = minRes - range * 0.1 + (range * 1.2 * i) / (nPoints - 1);
          const y = (1 / (std * Math.sqrt(2 * Math.PI))) * Math.exp(-0.5 * Math.pow((x - mean) / std, 2));
          normalX.push(x);
          normalY.push(y);
        }
        // Scale normal curve to match histogram: histogram uses probability density when histnorm='probability density'
        return (
          <Plot
            data={[
              {
                x: residuals,
                type: 'histogram',
                nbinsx: Math.max(15, Math.round(Math.sqrt(n))),
                marker: { color: colors.residual, opacity: 0.7 },
                name: 'Residuals',
                histnorm: 'probability density',
              },
              {
                x: normalX,
                y: normalY,
                type: 'scatter',
                mode: 'lines',
                name: 'Normal Curve',
                line: { color: '#ef4444', width: 2.5, dash: 'dash' },
              },
            ]}
            layout={{
              title: titleBelowModebar('Residual Distribution with Normal Overlay', { size: 14 }),
              paper_bgcolor: colors.paper,
              plot_bgcolor: colors.background,
              font: { color: colors.text, size: CHART_FONT_SIZE },
              xaxis: { title: { text: 'Residuals' }, gridcolor: colors.grid },
              yaxis: { title: { text: 'Density' }, gridcolor: colors.grid },
              legend: { orientation: 'h' as const, y: -0.2 },
              margin: { t: MODEBAR_TITLE_MARGIN_TOP, b: 80, l: 60, r: 20 },
              height: 420,
              annotations: [
                {
                  xref: 'paper',
                  yref: 'paper',
                  x: 0.98,
                  y: 0.95,
                  text: `Mean: ${mean.toFixed(4)}<br>Std: ${std.toFixed(4)}<br>n: ${n}`,
                  showarrow: false,
                  font: { size: CHART_FONT_SIZE, color: colors.text },
                  align: 'right',
                  bgcolor: colors.legendBg,
                  bordercolor: colors.grid,
                  borderwidth: 1,
                  borderpad: 4,
                },
              ],
            }}
            config={chartConfig}
            style={{ width: '100%' }}
          />
        );
      }

      // Task 5: QQ Plot (standalone full-size with proper quantiles)
      case 'residual_qq': {
        const { theoretical: theoreticalQuantiles, standardized: standardizedResiduals } =
          normalQQPoints(sortedOutputs.map((o) => o.residuals));
        // CD-2: guard the empty case so Math.min(...[]) can't yield Infinity.
        if (theoreticalQuantiles.length === 0) {
          return <ChartEmptyState message="No residuals to plot" height={400} />;
        }

        // Reference line (y = x for standardized residuals)
        const minQ = theoreticalQuantiles[0];
        const maxQ = theoreticalQuantiles[theoreticalQuantiles.length - 1];

        return (
          <Plot
            data={[
              {
                x: theoreticalQuantiles,
                y: standardizedResiduals,
                type: 'scatter',
                mode: 'markers',
                marker: { color: colors.residual, size: 6, opacity: 0.7 },
                name: 'Residuals',
                hovertemplate: 'Theoretical: %{x:.3f}<br>Sample: %{y:.3f}<extra></extra>',
              },
              {
                x: [minQ - 0.5, maxQ + 0.5],
                y: [minQ - 0.5, maxQ + 0.5],
                type: 'scatter',
                mode: 'lines',
                line: { color: '#ef4444', width: 2, dash: 'dash' },
                name: 'Reference (y = x)',
                hoverinfo: 'skip',
              },
            ]}
            layout={{
              title: titleBelowModebar('Normal Q-Q Plot', { size: 14 }),
              paper_bgcolor: colors.paper,
              plot_bgcolor: colors.background,
              font: { color: colors.text, size: CHART_FONT_SIZE },
              xaxis: { title: { text: 'Theoretical Quantiles' }, gridcolor: colors.grid },
              yaxis: { title: { text: 'Sample Quantiles (Standardized)' }, gridcolor: colors.grid },
              legend: { orientation: 'h' as const, y: -0.2 },
              margin: { t: MODEBAR_TITLE_MARGIN_TOP, b: 80, l: 60, r: 20 },
              height: 420,
            }}
            config={chartConfig}
            style={{ width: '100%' }}
          />
        );
      }

      case 'model_diagnostics': {
        const diagJobId = activeResult?.jobId || activeResult?.id;
        if (!serverBacked(activeResult) || !diagJobId || !selectedModelId) {
          return (
            <p className="text-sm text-[var(--on-surface-muted)] py-6">
              Influence, curve, rule and importance diagnostics need a run executed on this server with a selected model.
            </p>
          );
        }
        return (
          <Suspense fallback={<div className="flex items-center justify-center py-12"><Loader2 className="w-6 h-6 animate-spin text-[var(--accent-text)]" /></div>}>
            <ModelDiagnosticsPanel
              jobId={diagJobId}
              modelId={selectedModelId}
              group={selectedGroup ?? null}
              pooledModelName={selectedFitKind === 'global' ? 'global' : 'pooled'}
            />
          </Suspense>
        );
      }

      default:
        return null;
    }
  };

  // No data message
  if (!activeResult || modelStats.length === 0) {
    if (!hydrated) {
      return (
        <div className="space-y-6">
          <Card>
            <CardContent>
              <div className="flex flex-col items-center justify-center py-12">
                <div className="animate-spin rounded-full h-8 w-8 border-b-2 border-[var(--accent-text)] mb-4" />
                <p className="text-[var(--text-muted)] text-sm">Loading previous results...</p>
              </div>
            </CardContent>
          </Card>
        </div>
      );
    }
    return (
      <NoRunEmptyState
        shows="This tab shows one model's statistics, coefficients and diagnostic plots."
        icon={BarChart3}
      />
    );
  }

  return (
    <div className="space-y-6" ref={printRef}>
      {/* Which run this is is shown once, above every results tab (RunLabel). */}
      {!hasRealData && (
        <div className="flex items-center gap-2 px-3 py-2 rounded-lg bg-[color-mix(in_srgb,var(--warning)_10%,transparent)] border border-[color-mix(in_srgb,var(--warning)_30%,transparent)]">
          <AlertTriangle className="w-4 h-4 text-[var(--warning)]" />
          <span className="text-sm text-[var(--warning-text)]">
            No workflow results yet. Execute a workflow to see model details.
          </span>
        </div>
      )}

      <RunIssuesBanner result={activeResult} />

      {selectedFeatureNames.length > 0 && (
        <div className="flex flex-wrap items-center gap-2 px-3 py-2 rounded-lg bg-[color-mix(in_srgb,var(--accent-text)_8%,transparent)] border border-[color-mix(in_srgb,var(--accent-text)_20%,transparent)]">
          <Columns className="w-4 h-4 text-[var(--accent-text)]" />
          <span className="text-xs text-[var(--text-muted)] font-medium">
            Recipe selected features
          </span>
          {selectedFeatureNames.map((name) => (
            <Badge key={name} variant="info" size="sm">{name}</Badge>
          ))}
        </div>
      )}

      {/* Header with Model Selector and Export Buttons (Pass 17) */}
      <div className="flex flex-wrap items-end gap-4">
        <div className="flex-1 min-w-[200px] sm:min-w-[300px]">
          <label className="block text-xs font-medium text-[var(--text-muted)] mb-1">
            Selected Model
          </label>
          <Select
            aria-label="Selected Model"
            options={modelOptions}
            value={selectedModelKey}
            onChange={(value) => setSelectedModelKey(value ?? '')}
          />
        </div>
        <div className="flex flex-wrap gap-2">
          {/* ME-4: Save Model button */}
          <Button
            variant="outline"
            size="sm"
            onClick={async () => {
              if (!selectedModel || !activeResult) return;
              const jobId = activeResult.jobId || activeResult.id;
              if (!jobId) return;
              setSavingModel(true);
              try {
                const modelName = `${selectedModel.model}_${selectedModel.wflow_id}`.slice(0, 60);
                await fetchApi('/models/save', {
                  method: 'POST',
                  body: JSON.stringify({
                    name: modelName,
                    job_id: jobId,
                    model_id: selectedModelId,
                    metrics: {
                      test_rmse: selectedModel.test_rmse,
                      test_mae: selectedModel.test_mae,
                      test_smape: selectedModel.test_smape,
                      test_rsq: selectedModel.test_rsq,
                    },
                    config: {
                      model_type: selectedModel.model,
                      engine: selectedModel.engine,
                      formula: selectedModel.formula,
                    },
                  }),
                });
                toast.success('Model Saved', `"${modelName}" saved successfully.`);
              } catch (err) {
                const msg = err instanceof Error ? err.message : 'Failed to save model';
                toast.error('Save Failed', msg);
              } finally {
                setSavingModel(false);
              }
            }}
            disabled={!selectedModel || savingModel}
            aria-label="Save model to disk"
            title="Save model results and metadata to disk"
          >
            {savingModel ? (
              <Loader2 className="w-4 h-4 mr-1.5 animate-spin" />
            ) : (
              <Save className="w-4 h-4 mr-1.5" />
            )}
            <span className="hidden sm:inline">Save</span>
          </Button>
          <Button
            variant="outline"
            size="sm"
            onClick={handleExportAll}
            disabled={!selectedModel}
            aria-label="Export all data to CSV"
            title="Export all data (metrics, coefficients, outputs) to CSV"
          >
            <Download className="w-4 h-4 mr-1.5" />
            <span className="hidden sm:inline">Export All</span>
            <span className="sm:hidden">All</span>
          </Button>
          {/* MD-10: PDF export button */}
          <Button
            variant="outline"
            size="sm"
            onClick={handleExportPDF}
            disabled={!selectedModel}
            aria-label="Export to PDF"
            title="Export model details as a printable PDF report"
          >
            <Printer className="w-4 h-4 mr-1.5" />
            <span className="hidden sm:inline">Export PDF</span>
            <span className="sm:hidden">PDF</span>
          </Button>
        </div>
      </div>

      {/* MD-1: Collapsible Filters Panel */}
      <Card>
        <CardHeader
          className="select-none"
          onClick={filterVisibility.any ? () => setFiltersExpanded(!filtersExpanded) : undefined}
          expanded={filterVisibility.any ? filtersExpanded : undefined}
        >
          <span className="flex items-center justify-between w-full">
            <span className="flex items-center gap-2">
              <Filter className="w-5 h-5" />
              <span className="font-semibold">
                {filterVisibility.any ? 'Filters & Options' : 'Display Options'}
              </span>
              {(filterWorkflow || filterModelType || filterModelId || filterGroup) && (
                <Badge variant="warning" size="sm">
                  {[filterWorkflow, filterModelType, filterModelId, filterGroup].filter(Boolean).length} active
                </Badge>
              )}
            </span>
            <span className="flex items-center gap-2">
              <Badge variant="info" size="sm">{modelStats.length} models</Badge>
              {filterVisibility.any &&
                (filtersExpanded ? <ChevronUp className="w-4 h-4" aria-hidden="true" /> : <ChevronDown className="w-4 h-4" aria-hidden="true" />)}
            </span>
          </span>
        </CardHeader>
        <CardContent>
          {/* M1: plot / table display options stay visible at the top; the
              header collapses only the filter grid below. */}
          <div
            role="group"
            aria-label="Display options"
            className={`flex flex-wrap items-center gap-x-6 gap-y-3 ${showFilterGrid ? 'pb-4 mb-4 border-b border-[var(--border-primary)]' : ''}`}
          >
            <div className="flex items-center gap-2">
              <label className="text-xs font-medium text-[var(--text-muted)]">Plot Aggregation:</label>
              <div className="min-w-[120px]">
                <Select
                  options={AGGREGATION_OPTIONS}
                  value={aggregation}
                  onChange={(value) => setAggregation(value as AggregationLevel)}
                />
              </div>
            </div>
            <div className="flex items-center gap-2">
              <label className="text-xs font-medium text-[var(--text-muted)]">Split:</label>
              <div className="flex items-center gap-1 bg-[var(--bg-tertiary)] rounded-lg p-0.5">
                {(['all', 'train', 'test'] as SplitType[]).map((s) => (
                  <button
                    key={s}
                    onClick={() => setSplitFilter(s)}
                    aria-pressed={splitFilter === s}
                    className={`px-3 py-1 text-xs font-medium rounded-md transition-colors ${
                      splitFilter === s
                        ? 'bg-[var(--primary)] text-[var(--on-primary)] shadow-sm'
                        : 'text-[var(--text-muted)] hover:text-[var(--text-primary)] hover:bg-[var(--bg-hover)]'
                    }`}
                  >
                    {s === 'all' ? 'All' : s.charAt(0).toUpperCase() + s.slice(1)}
                  </button>
                ))}
              </div>
            </div>
            <div className="flex items-center gap-2">
              <label className="text-xs font-medium text-[var(--text-muted)]">Table Aggregation:</label>
              <div className="min-w-[120px]">
                <Select
                  options={AGGREGATION_OPTIONS}
                  value={tableAggregation}
                  onChange={(value) => setTableAggregation(value as AggregationLevel)}
                />
              </div>
            </div>
          </div>
          {showFilterGrid && (
          <>
            <p className="text-xs text-[var(--text-muted)] mb-3">
              These filters narrow the list under Selected Model.
            </p>
            <div className="ipad-portrait-stack grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-4 mb-4">
              {filterVisibility.workflow && (
              <div className="ipad-portrait-full">
                <label className="text-xs text-[var(--text-muted)] mb-1 block">Workflow</label>
                <Select
                  value={filterWorkflow}
                  onChange={(value) => setFilterWorkflow(value)}
                  options={workflowOptions}
                />
              </div>
              )}
              {filterVisibility.modelType && (
              <div className="ipad-portrait-full">
                <label className="text-xs text-[var(--text-muted)] mb-1 block">Model Type</label>
                <Select
                  value={filterModelType}
                  onChange={(value) => setFilterModelType(value)}
                  options={modelTypeOptions}
                />
              </div>
              )}
              {filterVisibility.modelId && (
              <div className="ipad-portrait-full">
                <label className="text-xs text-[var(--text-muted)] mb-1 block">Model ID</label>
                <Select
                  value={filterModelId}
                  onChange={(value) => setFilterModelId(value)}
                  options={modelIdOptions}
                />
              </div>
              )}
              {filterVisibility.group && (
                <div className="ipad-portrait-full">
                  <label className="text-xs text-[var(--text-muted)] mb-1 block">Group</label>
                  <Select
                    value={filterGroup}
                    onChange={(value) => setFilterGroup(value)}
                    options={groupOptions}
                  />
                </div>
              )}
            </div>
            {(filterWorkflow || filterModelType || filterModelId || filterGroup) && (
              <div className="flex items-center justify-end pt-3 border-t border-[var(--border-primary)]">
                <Button
                  variant="ghost"
                  size="sm"
                  onClick={() => {
                    setFilterWorkflow('');
                    setFilterModelType('');
                    setFilterModelId('');
                    setFilterGroup('');
                  }}
                >
                  Clear All Filters
                </Button>
              </div>
            )}
          </>
          )}
        </CardContent>
      </Card>

      {/* Main Content Grid (Pass 18: Responsive) */}
      <div className="ipad-portrait-stack grid grid-cols-12 gap-4 md:gap-6">
        {/* Left Column - Info Cards. Portrait stacks this above the charts even at lg (1024). */}
        <div className="ipad-portrait-full col-span-12 lg:col-span-4 space-y-4">
          {/* Model Info Card */}
          <Card>
            <CardHeader onClick={() => toggleSection('modelInfo')} expanded={expandedSections.modelInfo}>
              <span className="flex items-center justify-between w-full">
                <span className="flex items-center gap-2">
                  <Info className="w-4 h-4 text-[var(--accent-text)]" />
                  <span className="font-semibold">Model Information</span>
                </span>
                {expandedSections.modelInfo ? <ChevronUp className="w-4 h-4" aria-hidden="true" /> : <ChevronDown className="w-4 h-4" aria-hidden="true" />}
              </span>
            </CardHeader>
            {expandedSections.modelInfo && selectedModel && (
              <CardContent>
                <div className="space-y-3 text-sm">
                  <div className="flex justify-between">
                    <span className="text-[var(--text-muted)]">Workflow</span>
                    <span className="font-mono">{selectedModel.wflow_id}</span>
                  </div>
                  <div className="flex justify-between">
                    <span className="text-[var(--text-muted)]">Group</span>
                    <span className="font-mono">{selectedGroupLabel}</span>
                  </div>
                  {selectedFitKind && FIT_KIND_TEXT[selectedFitKind] && (
                    <div className="flex justify-between gap-3" data-testid="model-fit-kind">
                      <span className="text-[var(--text-muted)]">Fit</span>
                      <span className="font-mono text-right">{FIT_KIND_TEXT[selectedFitKind]}</span>
                    </div>
                  )}
                  <div className="flex justify-between">
                    <span className="text-[var(--text-muted)]">Model Type</span>
                    <span className="font-mono">{selectedModel.model}</span>
                  </div>
                  {/* Task 1: the formula lives in the dedicated "Model Formula"
                      panel (right column). Removed the duplicate row here so the
                      formula is shown exactly once. */}
                </div>
              </CardContent>
            )}
          </Card>

          {/* MD-9b: Performance Metrics Card with train/test/overall toggle */}
          <Card>
            <CardHeader onClick={() => toggleSection('metrics')} expanded={expandedSections.metrics}>
              <span className="flex items-center justify-between w-full">
                <span className="flex items-center gap-2">
                  <BarChart3 className="w-4 h-4 text-[var(--accent-text)]" />
                  <span className="font-semibold">Performance Metrics</span>
                </span>
                {expandedSections.metrics ? <ChevronUp className="w-4 h-4" aria-hidden="true" /> : <ChevronDown className="w-4 h-4" aria-hidden="true" />}
              </span>
            </CardHeader>
            {expandedSections.metrics && selectedModel && (
              <CardContent>
                {/* Split toggle */}
                <div className="flex gap-1 mb-3 p-0.5 rounded-lg bg-[var(--bg-tertiary)]">
                  {([
                    { key: 'overall', label: 'Test vs train' },
                    { key: 'train', label: 'Train' },
                    { key: 'test', label: 'Test' },
                    ...(selectedModel.cv_rmse != null ? [{ key: 'cv' as const, label: 'CV' }] : []),
                  ] as const).map(split => (
                    <button
                      key={split.key}
                      onClick={(e) => { e.stopPropagation(); setMetricSplitView(split.key); }}
                      className={`flex-1 px-2 py-1 rounded-md text-xs font-medium transition-colors ${
                        metricSplitView === split.key
                          ? 'bg-[var(--primary)] text-[var(--on-primary)]'
                          : 'text-[var(--text-muted)] hover:text-[var(--text-primary)]'
                      }`}
                    >
                      {split.label}
                    </button>
                  ))}
                </div>

                <div className="grid grid-cols-2 gap-3">
                  {[
                    { label: 'RMSE', key: 'rmse', train: selectedModel.train_rmse, test: selectedModel.test_rmse, cv: selectedModel.cv_rmse, provenance: selectedModel.test_rmse_provenance },
                    { label: 'MAE', key: 'mae', train: selectedModel.train_mae, test: selectedModel.test_mae, cv: selectedModel.cv_mae, provenance: selectedModel.test_mae_provenance },
                    { label: 'SMAPE', key: 'smape', train: selectedModel.train_smape, test: selectedModel.test_smape, cv: selectedModel.cv_smape, provenance: selectedModel.test_smape_provenance },
                    { label: 'R\u00B2', key: 'rsq', train: selectedModel.train_rsq, test: selectedModel.test_rsq, cv: selectedModel.cv_rsq, provenance: selectedModel.test_rsq_provenance },
                  ].map(metric => {
                    const def = METRIC_DEFINITIONS[metric.key];
                    const change =
                      metricSplitView === 'overall'
                        ? trainTestChange(metric.key, metric.train, metric.test)
                        : null;

                    // Pick value based on split view
                    const displayValue = metricSplitView === 'train'
                      ? metric.train
                      : metricSplitView === 'test'
                        ? metric.test
                        : metricSplitView === 'cv'
                          ? metric.cv
                          : metric.test; // overall shows test with train comparison
                    // The judgement behind the colour, as a word beside the value.
                    const rating =
                      displayValue == null ? null : getMetricRating(metric.label.toLowerCase(), displayValue);

                    return (
                      <div key={metric.label} className="p-3 bg-[var(--bg-tertiary)] rounded-lg">
                        <div className="flex items-center gap-1.5 text-xs text-[var(--text-muted)] mb-1">
                          <span>{metric.label}</span>
                          {def && (
                            <Tooltip
                              content={
                                <div className="space-y-1.5">
                                  <div className="font-medium">{def.term}</div>
                                  <div className="text-xs opacity-90">{def.description}</div>
                                  {def.goodRange && (
                                    <div className="text-xs text-[var(--accent-text)]">{def.goodRange}</div>
                                  )}
                                </div>
                              }
                              position="top"
                              maxWidth={280}
                            >
                              <HelpCircle className="w-3 h-3 text-[var(--text-muted)] hover:text-[var(--text-secondary)] cursor-help" />
                            </Tooltip>
                          )}
                        </div>
                        <div className="flex flex-wrap justify-between items-end gap-x-2">
                          <div className="min-w-0">
                            <span className="text-lg font-bold" style={{ color: displayValue == null ? undefined : getMetricColor(metric.label.toLowerCase(), displayValue) }}>
                              {kpi(metric.key, displayValue)}
                            </span>
                            {rating && (
                              <span
                                className="ml-1.5 text-xs font-medium"
                                style={{ color: STATUS_TEXT[rating] }}
                                data-testid="kpi-rating"
                              >
                                {STATUS_WORD[rating]}
                              </span>
                            )}
                            {metric.provenance === 'cv_mean' && metricSplitView !== 'cv' && (
                              <span className="block text-xs text-[var(--text-muted)]">CV mean, not a holdout score</span>
                            )}
                            {metric.provenance === 'holdout' && metricSplitView === 'test' && (
                              <span className="block text-xs text-[var(--text-muted)]">Holdout</span>
                            )}
                            {metric.provenance === 'recomputed_holdout' && metricSplitView === 'test' && (
                              <span className="block text-xs text-[var(--text-muted)]">Recomputed holdout</span>
                            )}
                            {change && (
                              <span
                                className={`text-xs ml-1 whitespace-nowrap ${CHANGE_TONE_CLASS[change.tone]}`}
                                title={change.title}
                                data-testid={`metric-change-${metric.key}`}
                                data-tone={change.tone}
                              >
                                {change.text}
                              </span>
                            )}
                          </div>
                          {metricSplitView === 'overall' && (
                            <span className="text-xs text-[var(--text-muted)] whitespace-nowrap">
                              Train: {kpi(metric.key, metric.train)}
                            </span>
                          )}
                          {metricSplitView !== 'overall' && (
                            <span className="text-xs text-[var(--text-muted)] uppercase font-medium">{metricSplitView}</span>
                          )}
                        </div>
                      </div>
                    );
                  })}
                </div>
                {metricSplitView === 'overall' && overfitNote(selectedModel) && (
                  <p
                    className="mt-3 flex items-start gap-1.5 text-xs text-[var(--warning-text)]"
                    role="note"
                    data-testid="overfit-note"
                  >
                    <AlertTriangle className="w-3.5 h-3.5 mt-0.5 flex-shrink-0" aria-hidden="true" />
                    <span>{overfitNote(selectedModel)}</span>
                  </p>
                )}
                {pooledGroupWithoutTrainRows && (
                  <p className="mt-3 text-xs text-[var(--text-muted)]" data-testid="pooled-train-note">
                    No train scores for {selectedGroup}: one model was fitted on all groups, and
                    this run records that model's training rows as one series, not per group. The
                    scores shown are {selectedGroup}'s own holdout rows.
                  </p>
                )}
              </CardContent>
            )}
          </Card>

          {/* Hyperparameters Card */}
          {selectedModel?.parameters && (
            <Card>
              <CardHeader onClick={() => toggleSection('hyperparameters')} expanded={expandedSections.hyperparameters}>
                <span className="flex items-center justify-between w-full">
                  <span className="flex items-center gap-2">
                    <GitBranch className="w-4 h-4 text-[var(--accent-text)]" />
                    <span className="font-semibold">Hyperparameters</span>
                    {selectedModel.engine && (
                      <Badge variant="outline" className="text-xs">
                        {selectedModel.engine}
                      </Badge>
                    )}
                  </span>
                  {expandedSections.hyperparameters ? <ChevronUp className="w-4 h-4" aria-hidden="true" /> : <ChevronDown className="w-4 h-4" aria-hidden="true" />}
                </span>
              </CardHeader>
              {expandedSections.hyperparameters && (
                <CardContent>
                  <div className="space-y-1">
                    {(() => {
                      try {
                        const params = typeof selectedModel.parameters === 'string'
                          ? JSON.parse(selectedModel.parameters)
                          : selectedModel.parameters;
                        return Object.entries(params).map(([k, v]) => (
                          <div key={k} className="flex items-center justify-between py-1 px-2 rounded hover:bg-[var(--bg-tertiary)]">
                            <span className="text-sm text-[var(--text-secondary)] font-mono">{k}</span>
                            <span className="text-sm font-mono font-medium text-[var(--text-primary)]">
                              {v === null || v === 'None' ? (
                                <span className="text-[var(--text-muted)] italic">None</span>
                              ) : (
                                String(v)
                              )}
                            </span>
                          </div>
                        ));
                      } catch {
                        return <div className="text-xs text-[var(--text-muted)]">{String(selectedModel.parameters)}</div>;
                      }
                    })()}
                  </div>
                </CardContent>
              )}
            </Card>
          )}

          {/* Traffic Light Diagnostics */}
          <Card>
            <CardHeader onClick={() => toggleSection('diagnostics')} expanded={expandedSections.diagnostics}>
              <span className="flex items-center justify-between w-full">
                <span className="flex flex-wrap items-center gap-x-2 gap-y-0.5 min-w-0">
                  <Activity className="w-4 h-4 text-[var(--accent-text)]" />
                  <span className="font-semibold">Residual Diagnostics</span>
                  {residualDiagnostics.n > 0 && (
                    <span className="text-xs text-[var(--text-muted)]" data-testid="diagnostics-rows">
                      {diagnosticsRows}
                    </span>
                  )}
                </span>
                {expandedSections.diagnostics ? <ChevronUp className="w-4 h-4" aria-hidden="true" /> : <ChevronDown className="w-4 h-4" aria-hidden="true" />}
              </span>
            </CardHeader>
            {expandedSections.diagnostics && hasDiagnostics && (
              <CardContent>
                {computedDiagnostics.length > 0 && (
                  <div className="space-y-2" data-testid="diagnostics-computed">
                    <p className="text-xs text-[var(--text-muted)]">
                      Computed here from the residuals of the rows shown. Change Split to check
                      train or test rows on their own.
                    </p>
                    {computedDiagnostics.map((row) => (
                      <TrafficLight
                        key={row.key}
                        status={row.status}
                        label={row.label}
                        value={row.value}
                        tooltipKey={row.key === 'durbin_watson' ? 'durbin_watson' : undefined}
                      />
                    ))}
                  </div>
                )}
                {storedDiagnostics.length > 0 && (
                  <div
                    className={`space-y-2 ${computedDiagnostics.length > 0 ? 'mt-4' : ''}`}
                    data-testid="diagnostics-stored"
                  >
                    <p className="text-xs text-[var(--text-muted)]">
                      Stored when the model was fitted: tests on the training residuals
                      {selectedModel?.n_obs_train ? ` (n=${selectedModel.n_obs_train})` : ''}. A dash
                      means this model did not store the test.
                    </p>
                    {storedDiagnostics.map((row) => (
                      <TrafficLight
                        key={row.key}
                        status={row.status}
                        label={row.label}
                        value={row.value}
                        tooltipKey={row.key === 'breusch_pagan' ? undefined : row.key}
                      />
                    ))}
                  </div>
                )}
              </CardContent>
            )}
          </Card>

        </div>

        {/* Right Column - Charts (Responsive: Full width on mobile, 2/3 on desktop) */}
        <div className="ipad-portrait-full col-span-12 lg:col-span-8 space-y-4">
          {/* Model Formula Card */}
          <Card>
            <CardHeader onClick={() => toggleSection('modelFormula')} expanded={expandedSections.modelFormula}>
              <span className="flex items-center justify-between w-full">
                <span className="flex items-center gap-2">
                  <span className="font-semibold">Model Formula</span>
                  <span className="text-[var(--text-muted)] mx-2">-</span>
                  <span className="font-mono text-xs text-[var(--accent-text)] font-bold">
                    {selectedModel?.model_id || 'N/A'}
                  </span>
                </span>
                {expandedSections.modelFormula ? <ChevronUp className="w-4 h-4" aria-hidden="true" /> : <ChevronDown className="w-4 h-4" aria-hidden="true" />}
              </span>
            </CardHeader>
            {expandedSections.modelFormula && selectedModel && (
              <CardContent>
                <div className="space-y-3">
                  <div className="flex items-center gap-2">
                    <span className="text-xs text-[var(--text-muted)]">Workflow ID:</span>
                    <span className="font-mono text-sm">{selectedModel.wflow_id}</span>
                  </div>
                  {selectedModel.formula && (
                    <div className="mt-2">
                      <div className="p-3 bg-[var(--bg-tertiary)] rounded-lg font-mono text-sm break-all whitespace-pre-wrap max-h-48 overflow-y-auto">
                        {selectedModel.formula}
                      </div>
                    </div>
                  )}
                </div>
              </CardContent>
            )}
          </Card>

          {/* MD-B / B2: Analysis views grouped into 3 labelled altitudes
              (Forecast · Diagnostics · Attribution) instead of 10 flat pills.
              Active state uses --accent-text on --surface-2 (never white-on-
              emerald) with a left accent bar + aria-current. */}
          <div className="flex flex-wrap items-end justify-between gap-3">
            <div className="flex flex-wrap items-start gap-x-4 gap-y-3">
              {([
                {
                  group: 'Forecast',
                  views: [
                    { id: 'forecast', label: 'Forecast vs Actuals', icon: TrendingUp, requiresOutputs: true },
                  ],
                },
                {
                  group: 'Diagnostics',
                  views: [
                    { id: 'residuals', label: 'Residuals', icon: Activity, requiresOutputs: true },
                    { id: 'residual_histogram', label: 'Histogram', icon: BarChart3, requiresOutputs: true },
                    { id: 'residual_qq', label: 'QQ Plot', icon: Activity, requiresOutputs: true },
                    { id: 'acf', label: 'ACF / PACF', icon: BarChart3, requiresOutputs: true },
                    { id: 'scatter', label: 'Actual vs Fitted', icon: Activity, requiresOutputs: true },
                    { id: 'cv_folds', label: 'CV Folds', icon: GitBranch, requiresOutputs: false },
                    { id: 'model_diagnostics', label: 'Influence / Curves / Rules', icon: AlertCircle, requiresOutputs: false },
                  ],
                },
                {
                  group: 'Attribution',
                  views: [
                    { id: 'coefficients', label: 'Coefficients', icon: TrendingUp, requiresOutputs: false },
                    { id: 'coefficients_table', label: 'Coefficients Table', icon: Rows, requiresOutputs: false },
                  ],
                },
              ] as const).map((grp) => (
                <div key={grp.group} className="flex flex-col gap-1">
                  <span className="text-xs font-semibold uppercase tracking-wider text-[var(--text-faint)] px-1">
                    {grp.group}
                  </span>
                  <div className="flex flex-wrap gap-1.5" role="group" aria-label={`${grp.group} views`}>
                    {grp.views.map((view) => {
                      const isDisabled = view.requiresOutputs && outputs.length === 0;
                      const isActive = analysisView === view.id;
                      return (
                        <button
                          key={view.id}
                          onClick={() => {
                            if (isDisabled) return;
                            coefficientsByFallback.current = false;
                            setAnalysisView(view.id as AnalysisView);
                          }}
                          disabled={isDisabled}
                          aria-current={isActive ? 'true' : undefined}
                          title={isDisabled ? 'Requires output data (not available for grouped CV)' : undefined}
                          className={`flex items-center gap-1.5 px-2.5 py-1.5 rounded-md text-xs sm:text-sm font-medium transition-colors border-l-2 ${
                            isActive
                              ? 'bg-[var(--surface-2)] text-[var(--accent-text)] border-[var(--primary)]'
                              : isDisabled
                              ? 'bg-[var(--surface-2)] text-[var(--muted)] opacity-50 cursor-not-allowed border-transparent'
                              : 'bg-[var(--surface-2)] text-[var(--on-surface-muted)] hover:text-[var(--on-surface)] border-transparent'
                          }`}
                        >
                          <view.icon className="w-4 h-4 flex-shrink-0" />
                          <span className="whitespace-nowrap">{view.label}</span>
                        </button>
                      );
                    })}
                  </div>
                </div>
              ))}
            </div>
            {outputs.length > 0 && (
              <Button
                variant="outline"
                size="sm"
                onClick={() => {
                  const exportData = outputs.map(o => ({
                    date: o.date ? (typeof o.date === 'string' ? o.date : outputTimestamp(o.date) ?? '') : undefined,
                    actuals: o.actuals,
                    fitted: o.fitted,
                    residuals: o.residuals,
                    split: o.split,
                    model: o.model,
                    wflow_id: o.wflow_id,
                    group: o.group,
                    model_id: o.model_id,
                  }));
                  exportOutputsToCSV(exportData, `outputs_${selectedModelId}`);
                }}
                aria-label="Export outputs to CSV"
                title="Export outputs to CSV"
              >
                <Download className="w-4 h-4 mr-1.5" />
                Export Data
              </Button>
            )}
          </div>

          {/* Chart Container */}
          <Card>
            <CardContent className="p-4">
              {renderAnalysisContent()}
            </CardContent>
          </Card>

          {/* MD-C: the always-on "Residuals vs Fitted (OLS Smoother)" EDA card
              was removed — the Diagnostics → Residuals view already renders the
              canonical residual-vs-fitted panel, so this duplicated ink/scroll.
              Residual-vs-fitted now lives in exactly one place. */}

          {/* MD-8: Dynamic Table Card with Long/Wide toggle */}
          <Card>
            <CardHeader onClick={() => toggleSection('dynamicTable')} expanded={expandedSections.dynamicTable}>
              <span className="flex items-center justify-between w-full">
                <span className="flex items-center gap-2">
                  <Database className="w-4 h-4 text-[var(--accent-text)]" />
                  <span className="font-semibold">Dynamic Table</span>
                  <Badge variant="info" size="sm">
                    {tableAggregation === 'D' ? 'Daily' :
                     tableAggregation === 'W' ? 'Weekly' :
                     tableAggregation === 'M' ? 'Monthly' :
                     tableAggregation === 'Q' ? 'Quarterly' :
                     tableAggregation === 'Y' ? 'Yearly' :
                     tableAggregation === 'ML' ? 'Month Name' : 'Split'}
                  </Badge>
                </span>
                {expandedSections.dynamicTable ? <ChevronUp className="w-4 h-4" aria-hidden="true" /> : <ChevronDown className="w-4 h-4" aria-hidden="true" />}
              </span>
            </CardHeader>
            {expandedSections.dynamicTable && (
              <CardContent>
                {outputs.length > 0 ? (
                  <DynamicTableContent outputs={outputs} aggregation={tableAggregation} />
                ) : (
                  <div className="text-center py-8 text-[var(--text-muted)]">
                    <Database className="w-12 h-12 mx-auto mb-3 opacity-50" />
                    <p className="text-sm">No output data available for aggregation</p>
                  </div>
                )}
              </CardContent>
            )}
          </Card>
        </div>
      </div>

      {/* MD-9: Coefficients Table - full width for readability */}
      <SignViolationBanner coefficients={coefficients} />
      <Card className="mt-4">
        <CardHeader
          onClick={() => toggleSection('coefficients')}
          expanded={expandedSections.coefficients}
          actions={
            coefficients.length > 0 ? (
                <Button
                  variant="ghost"
                  size="sm"
                  onClick={() => {
                    const exportData = coefficients.map((c) => ({
                      variable: c.variable,
                      coefficient: c.coefficient,
                      std_error: c.std_error,
                      p_value: c.p_value,
                      vif: c.vif,
                      expected_sign: c.expected_sign,
                      sign_consistent: c.sign_consistent,
                      model: c.model,
                      wflow_id: c.wflow_id,
                      group: c.group,
                      model_id: c.model_id,
                    }));
                    exportCoefficientsToCSV(exportData, `coefficients_${selectedModelId}`);
                  }}
                  aria-label="Export coefficients to CSV"
                  title="Export coefficients to CSV"
                >
                  <Download className="w-3.5 h-3.5" />
                </Button>
            ) : undefined
          }
        >
          <span className="flex items-center justify-between w-full">
            <span className="flex items-center gap-2">
              <TrendingUp className="w-4 h-4 text-[var(--accent-text)]" />
              <span className="font-semibold">Model Coefficients</span>
              {coefficientsGroup && (
                <span className="text-xs px-1.5 py-0.5 rounded bg-[var(--bg-tertiary)] text-[var(--text-muted)] font-mono">
                  {coefficientsGroup}
                </span>
              )}
            </span>
            <span className="flex items-center gap-2">
              {expandedSections.coefficients ? (
                <ChevronUp className="w-4 h-4" aria-hidden="true" />
              ) : (
                <ChevronDown className="w-4 h-4" aria-hidden="true" />
              )}
            </span>
          </span>
        </CardHeader>
        {expandedSections.coefficients && (
          <CardContent className="p-0">
            {coefficients.length > 0 ? (
              <div className="space-y-2 p-3">
                <DataTable
                  columns={coefficientColumns}
                  data={coefficientTableRows}
                  keyField="variable"
                  compact
                  maxHeight="400px"
                  stickyHeader
                />
              </div>
            ) : (
              <div className="p-4 text-center text-[var(--text-muted)] text-sm">
                No coefficients available
              </div>
            )}
          </CardContent>
        )}
      </Card>
    </div>
  );
}

// MD-8: Helper component for Dynamic Table with Long/Wide toggle
interface DynamicTableContentProps {
  outputs: Array<{
    date?: Date | string;
    actuals: number;
    fitted: number;
    residuals: number;
    split?: string;
  }>;
  aggregation: AggregationLevel;
}

function DynamicTableContent({ outputs, aggregation }: DynamicTableContentProps) {
  const [viewMode, setViewMode] = useState<TableViewMode>('long');
  const [aggFunc, setAggFunc] = useState<TableAggFunc>('mean');

  const aggregatedData = useMemo(() => {
    return aggregateOutputs(outputs, aggregation);
  }, [outputs, aggregation]);

  // Wide/pivoted view: periods as columns, metrics as rows
  const wideData = useMemo(() => {
    if (viewMode !== 'wide' || aggregatedData.length === 0) return [];

    const metrics = ['actuals', 'fitted', 'residuals', 'count'] as const;
    return metrics.map(metric => {
      const row: Record<string, unknown> = { metric };
      aggregatedData.forEach(item => {
        row[item.period] = metric === 'count'
          ? item.count
          : (item as unknown as Record<string, number>)[metric];
      });
      return row;
    });
  }, [aggregatedData, viewMode]);

  // Re-aggregate with selected function (for long view)
  const reaggregatedData = useMemo(() => {
    if (aggFunc === 'mean') return aggregatedData;

    // Re-group from raw outputs
    const sorted = [...outputs].sort((a, b) => {
      if (!a.date || !b.date) return 0;
      const dateA = typeof a.date === 'string' ? new Date(a.date) : a.date;
      const dateB = typeof b.date === 'string' ? new Date(b.date) : b.date;
      return dateA.getTime() - dateB.getTime();
    });

    const groups = new Map<string, typeof sorted>();

    sorted.forEach(output => {
      let key: string;
      if (!output.date) return;
      const date = typeof output.date === 'string' ? new Date(output.date) : output.date;

      if (aggregation === 'S') key = output.split || 'unknown';
      else if (aggregation === 'ML') key = date.toLocaleString('default', { month: 'long' });
      else if (aggregation === 'D') key = outputDay(output.date) ?? '';
      else if (aggregation === 'W') {
        const year = date.getFullYear();
        const week = Math.ceil((date.getTime() - new Date(year, 0, 1).getTime()) / (7 * 24 * 60 * 60 * 1000));
        key = `${year}-W${week.toString().padStart(2, '0')}`;
      } else if (aggregation === 'M') key = `${date.getFullYear()}-${(date.getMonth() + 1).toString().padStart(2, '0')}`;
      else if (aggregation === 'Q') {
        const quarter = Math.ceil((date.getMonth() + 1) / 3);
        key = `${date.getFullYear()}-Q${quarter}`;
      } else if (aggregation === 'Y') key = date.getFullYear().toString();
      else key = outputDay(output.date) ?? '';

      if (!groups.has(key)) groups.set(key, []);
      groups.get(key)!.push(output);
    });

    return Array.from(groups.entries()).map(([period, items]) => {
      const count = items.length;
      let actuals: number;
      let fitted: number;
      let residuals: number;

      if (aggFunc === 'sum') {
        actuals = items.reduce((sum, item) => sum + item.actuals, 0);
        fitted = items.reduce((sum, item) => sum + item.fitted, 0);
        residuals = items.reduce((sum, item) => sum + item.residuals, 0);
      } else {
        // count
        actuals = count;
        fitted = count;
        residuals = count;
      }

      return { period, date: null, actuals, fitted, residuals, count };
    });
  }, [outputs, aggregation, aggFunc, aggregatedData]);

  // Long view columns
  const longColumns: Column<typeof aggregatedData[0]>[] = [
    {
      key: 'period',
      header: aggregation === 'S' ? 'Split' :
              aggregation === 'ML' ? 'Month' : 'Date/Period',
      sortable: true
    },
    {
      key: 'actuals',
      header: `Actuals (${aggFunc})`,
      sortable: true,
      align: 'right',
      render: (value) => <span className="font-mono">{formatMetric(value as number, 2)}</span>,
    },
    {
      key: 'fitted',
      header: `Fitted (${aggFunc})`,
      sortable: true,
      align: 'right',
      render: (value) => <span className="font-mono">{formatMetric(value as number, 2)}</span>,
    },
    {
      key: 'residuals',
      header: `Residuals (${aggFunc})`,
      sortable: true,
      align: 'right',
      render: (value) => {
        const val = value as number;
        return (
          <span className={Math.abs(val) > 10 ? 'font-mono text-[var(--destructive-text)]' : 'font-mono'}>
            {formatMetric(val, 2)}
          </span>
        );
      },
    },
    {
      key: 'count',
      header: 'Count',
      sortable: true,
      align: 'right',
      render: (value) => <span className="font-mono text-[var(--text-muted)]">{String(value)}</span>,
    },
  ];

  // Wide view columns
  const wideColumns: Column<Record<string, unknown>>[] = useMemo(() => {
    if (wideData.length === 0) return [];
    const firstRow = wideData[0];
    const periods = Object.keys(firstRow).filter(k => k !== 'metric');
    return [
      { key: 'metric', header: 'Metric', sortable: false },
      ...periods.map(p => ({
        key: p,
        header: p,
        sortable: false,
        align: 'right' as const,
        render: (value: unknown) => {
          if (typeof value === 'number') {
            return <span className="font-mono">{formatMetric(value, 2)}</span>;
          }
          return <span className="font-mono">{String(value ?? '-')}</span>;
        },
      })),
    ];
  }, [wideData]);

  return (
    <div className="space-y-3">
      {/* Controls: View mode toggle + Aggregation function */}
      <div className="flex flex-wrap items-center gap-3">
        <div className="flex gap-1 p-0.5 rounded-lg bg-[var(--bg-tertiary)]">
          <button
            onClick={() => setViewMode('long')}
            className={`flex items-center gap-1.5 px-3 py-1.5 rounded-md text-xs font-medium transition-colors ${
              viewMode === 'long'
                ? 'bg-[var(--primary)] text-[var(--on-primary)]'
                : 'text-[var(--text-muted)] hover:text-[var(--text-primary)]'
            }`}
            title="Long format (rows = periods)"
          >
            <Rows className="w-3.5 h-3.5" />
            Long
          </button>
          <button
            onClick={() => setViewMode('wide')}
            className={`flex items-center gap-1.5 px-3 py-1.5 rounded-md text-xs font-medium transition-colors ${
              viewMode === 'wide'
                ? 'bg-[var(--primary)] text-[var(--on-primary)]'
                : 'text-[var(--text-muted)] hover:text-[var(--text-primary)]'
            }`}
            title="Wide format (columns = periods)"
          >
            <Columns className="w-3.5 h-3.5" />
            Wide
          </button>
        </div>

        {viewMode === 'long' && (
          <div className="flex items-center gap-2">
            <label className="text-xs text-[var(--text-muted)]">Aggregation:</label>
            <Select
              options={[
                { value: 'mean', label: 'Mean' },
                { value: 'sum', label: 'Sum' },
                { value: 'count', label: 'Count' },
              ]}
              value={aggFunc}
              onChange={(v) => setAggFunc(v as TableAggFunc)}
            />
          </div>
        )}
      </div>

      {/* Table */}
      <div className="overflow-x-auto">
        {viewMode === 'long' ? (
          <DataTable
            columns={longColumns}
            data={reaggregatedData}
            keyField="period"
            compact
            maxHeight="384px"
            stickyHeader
          />
        ) : (
          <DataTable
            columns={wideColumns}
            data={wideData}
            keyField="metric"
            compact
            maxHeight="384px"
            stickyHeader
          />
        )}
      </div>
    </div>
  );
}
