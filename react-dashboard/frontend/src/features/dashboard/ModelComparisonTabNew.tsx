/**
 * Model Comparison Tab - Orchestrator
 *
 * Comparison sub-tab, top to bottom: the controls that shape every panel
 * (Filters & Options, Metrics & Ranking, Variable Filters, presets/views/
 * decimals), then the results (winner banner, time series, Summary
 * Statistics, the Model Leaderboard, Metrics by Aggregation, per-group and
 * per-model analysis).
 *
 * C1: Plot Date Aggregation control on time series chart
 * C4: Grouped Analysis toggle (averages a nested run's groups per model)
 * H3: Fullscreen/focus mode for charts
 * H4: Dynamic metric selector for slicers (wired via selectedMetrics state)
 * Also: composite ranking, small-multiples grid view and the stacking sub-tab.
 * Backtest is a dashboard tab of its own (features/backtest/BacktestTab).
 */

import { useState, useMemo, useCallback, useEffect, useRef, lazy, Suspense } from 'react';
import { createPortal } from 'react-dom';
import { SafePlot as Plot } from '../../components/charts/SafePlot';
import { getPlotlyThemeTokens, usePlotlyThemeLayout } from '../../components/charts/plotlyTheme';
import { ForecastActualsChart } from '../../components/charts/ForecastActualsChart';
import {
  LineChart,
  Table2,
  BarChart3,
  Activity,
  Search,
  Download,
  GitCompare,
  Maximize2,
  X,
  LayoutGrid,
  Loader2,
  Grid3X3,
  Layers,
  SlidersHorizontal,
} from 'lucide-react';
import { SectionSkeleton } from '../../components/common/SectionSkeleton';
import { Select } from '../../components/ui/Select';
import { MultiSelect } from '../../components/ui/MultiSelect';
import { Input } from '../../components/ui/Input';
import { Button } from '../../components/ui/Button';
import { Switch } from '../../components/ui/Switch';
import { useThemeStore } from '../../store/themeStore';
import { useResultsStore } from '../../store/resultsStore';
import { AsOfRunNotice } from './AsOfRunNotice';
import { RunIssuesBanner } from './RunIssuesBanner';
import { useNavigationStore } from '../../store/navigationStore';
import { MetricsRankingPanel, type MetricConstraint } from '../../components/dashboard/MetricsRankingPanel';
import { QuickPresets } from '../../components/dashboard/QuickPresets';
import { CustomViewManager, type ViewState } from '../../components/dashboard/CustomViewManager';
import { VariableFilterPanel } from '../../components/filters/VariableFilterPanel';
import type { VariableFilterState } from '../../components/filters/VariableFilterPanel';
import { exportModelComparisonToCSV, exportOutputsToCSV, exportCoefficientsToCSV } from '../../utils/csvExport';
// B7/B9: the report-export (MC4) and conformal-method-comparison (MC7) blocks
// were removed from Model Comparison (roadmap Phase 3). The only export entry
// points here are CSV (kept below) and the dedicated Reports tab.
import { getDecimalPrecision, setDecimalPrecision } from '../../utils/numberFormat';
import type {
  OutputRow,
  ModelFilters,
  AggregationLevel,
  WorkflowResult,
} from '../../types/modelResults';
import { useGlobalFilters } from '../../hooks/useGlobalFilters';
import { describeRankingBasis, resolveRankingBasis } from '../../utils/modelRanking';
import { useDrillDown } from '../../hooks/useDrillDown';
import { useDashboardFilterStore } from '../../store/dashboardFilterStore';
import { DrillDownBreadcrumb } from '../../components/common/DrillDownBreadcrumb';
import { ChartTypeSelector, type ChartType } from '../../components/common/ChartTypeSelector';

// Sub-components
import {
  CollapsiblePanel,
  FilterBar,
  ModelSummaryTable,
  MetricsByAggregationSection,
  ModelAnalysisSection,
  METRICS,
  AGGREGATION_LEVELS,
  PLOT_AGGREGATION_OPTIONS,
  aggregateOutputsByPeriod,
  computeCompositeScores,
  describeCompositeWeights,
} from './model-comparison';
import type { PlotAggregation, MetricWeight } from './model-comparison';
import { QuickComparePanel } from '../../components/dashboard/QuickComparePanel';
import { SignificancePanel } from './model-comparison/SignificancePanel';
import { NoRunEmptyState } from '../../components/common/NoRunEmptyState';
import { useOnboardingStore } from '../../store/onboardingStore';
import { WinnerBanner } from '../../components/dashboard/WinnerBanner';
import { MetricHeatmap } from '../../components/charts/MetricHeatmap';
import { CompareProfiler } from './CompareProfiler';
import { profilerModelsFromSelection } from './compareProfilerUtils';
// Imported by path, not through the barrel above: the helper is pure data
// shaping and is needed even where the barrel's components are stubbed.
import { averageOutputsAcrossGroups } from './model-comparison/groupedOutputs';

import { CalibrationChart } from '../../components/charts/CalibrationChart';
import { useIntervalCalibration } from '../../hooks/useIntervalCalibration';
import {
  PerGroupErrorChart,
  type PerGroupMetric,
  type PerGroupSplit,
} from '../../components/charts/PerGroupErrorChart';
import { leaderboardScopeKey } from '../leaderboard/leaderboardTypes';
import { outputTimestamp } from '../../utils/outputDates';

// Lazy-loaded sub-tabs
// Stacking is a first-class Model Comparison sub-tab (ultrareview FEAT-STACK).
// Optional kill-switch remains for ops: VITE_ENABLE_STACKING=0.
const StackingPanel = lazy(() =>
  import('../stacks/StackingPanel').then((m) => ({ default: m.StackingPanel })),
);
// The Model Leaderboard (Pareto front, desirability scoring) is part of
// Compare rather than a dashboard tab of its own.
const ModelLeaderboard = lazy(() =>
  import('../leaderboard/ModelLeaderboard').then((m) => ({ default: m.ModelLeaderboard })),
);

type ComparisonSubTab = 'comparison' | 'stacking';

// ============================================
// Fullscreen Modal (H3)
// ============================================

interface FullscreenModalProps {
  isOpen: boolean;
  onClose: () => void;
  title: string;
  children: React.ReactNode;
}

const FULLSCREEN_FOCUSABLE =
  'a[href], button:not([disabled]), textarea:not([disabled]), input:not([disabled]), select:not([disabled]), [tabindex]:not([tabindex="-1"])';

function FullscreenModal({ isOpen, onClose, title, children }: FullscreenModalProps) {
  const dialogRef = useRef<HTMLDivElement>(null);
  const closeRef = useRef<HTMLButtonElement>(null);

  // H-P0-11: Escape closes (preventDefault so the Spatial Hub's Escape-to-home
  // handler, which honours defaultPrevented and any live dialog, stays put) and
  // Tab is trapped inside the dialog. Focus returns to the trigger on close.
  useEffect(() => {
    if (!isOpen) return;
    const previous = document.activeElement as HTMLElement | null;
    closeRef.current?.focus();
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        e.preventDefault();
        onClose();
        return;
      }
      if (e.key !== 'Tab' || !dialogRef.current) return;
      const focusable = dialogRef.current.querySelectorAll<HTMLElement>(FULLSCREEN_FOCUSABLE);
      if (focusable.length === 0) return;
      const first = focusable[0];
      const last = focusable[focusable.length - 1];
      if (e.shiftKey && document.activeElement === first) {
        e.preventDefault();
        last.focus();
      } else if (!e.shiftKey && document.activeElement === last) {
        e.preventDefault();
        first.focus();
      }
    };
    document.addEventListener('keydown', onKeyDown);
    return () => {
      document.removeEventListener('keydown', onKeyDown);
      previous?.focus?.();
    };
  }, [isOpen, onClose]);

  if (!isOpen || typeof document === 'undefined') return null;

  // Portaled to document.body: a backdrop-filter ancestor (Spatial Hub surface)
  // would otherwise become the containing block for `fixed` and clip the overlay.
  return createPortal(
    <div
      className="fixed inset-0 z-[var(--z-modal)] bg-black/80 flex items-center justify-center p-4"
      onClick={onClose}
    >
      <div
        ref={dialogRef}
        role="dialog"
        aria-modal="true"
        aria-label={title}
        data-testid="comparison-focus-dialog"
        onClick={(e) => e.stopPropagation()}
        className="bg-[var(--bg-primary)] rounded-lg w-[99vw] h-[95dvh] max-h-[calc(100dvh-env(safe-area-inset-top,0px)-env(safe-area-inset-bottom,0px)-2rem)] flex flex-col"
      >
        <div className="flex items-center justify-between px-4 py-2 border-b border-[var(--border-primary)]">
          <span className="font-medium text-[var(--text-primary)]">{title}</span>
          <Button ref={closeRef} variant="ghost" size="sm" onClick={onClose} aria-label="Close focus mode">
            <X className="w-5 h-5" />
          </Button>
        </div>
        <div className="flex-1 overflow-auto p-4">
          {children}
        </div>
      </div>
    </div>,
    document.body,
  );
}

// ============================================
// Time Series Plot Component
// ============================================

interface TimeSeriesPlotProps {
  outputs: OutputRow[];
  selectedModels: string[];
  showResiduals?: boolean;
  isDark: boolean;
  plotAggregation: PlotAggregation;
  fullHeight?: boolean;
  /** Callback when a data point is clicked (for cross-tile filtering) */
  onPointClick?: (modelName: string, date: string | null) => void;
}

function TimeSeriesPlot({ outputs, selectedModels, showResiduals = false, isDark, plotAggregation, fullHeight, onPointClick }: TimeSeriesPlotProps) {
  // C1: aggregate by selected period, then delegate to the shared
  // <ForecastActualsChart> (B3 / MD-D). This is the SAME component Model
  // Details and the Reports tile render — one forecast picture, not three.
  const aggregatedOutputs = useMemo(
    () => aggregateOutputsByPeriod(outputs, plotAggregation),
    [outputs, plotAggregation]
  );

  return (
    <ForecastActualsChart
      outputs={aggregatedOutputs}
      selectedModels={selectedModels}
      isDark={isDark}
      showResiduals={showResiduals}
      height={fullHeight ? '85dvh' : 500}
      title={showResiduals ? 'Residuals Over Time' : 'Model Comparison: Fitted vs Actual'}
      onPointClick={onPointClick}
    />
  );
}

// ============================================
// Main Component
// ============================================

export function ModelComparisonTab() {
  const { theme } = useThemeStore();
  const isDark = theme === 'dark';
  // H-P1-50: Plotly cannot read CSS variables, so mini charts take resolved palette tokens.
  const { themeKey: miniThemeKey } = usePlotlyThemeLayout();
  // eslint-disable-next-line react-hooks/exhaustive-deps
  const miniTokens = useMemo(() => getPlotlyThemeTokens(), [miniThemeKey]);

  // Global dashboard filters
  const globalFilters = useGlobalFilters();

  const {
    getActiveResult,
    getFilteredOutputs,
    getRankedModels,
    getFilteredStats,
    getCascadedFilterOptions,
    aggregateByPeriod,
    savedFilters,
    setSavedFilters,
    hydrated,
    results,
  } = useResultsStore();

  const activeResult = getActiveResult();

  const [filters, setFilters] = useState<ModelFilters>(() => savedFilters);
  // Persist filters to localStorage via store
  useEffect(() => { setSavedFilters(filters); }, [filters, setSavedFilters]);

  const [showResiduals, setShowResiduals] = useState(false);
  // Summary Statistics opens on the columns that fit a desktop card without
  // scrolling sideways: the model, its score, the test metrics, D-W and Max P.
  // Train metrics, the formula and the further diagnostics are one switch away.
  const [showTrainMetrics, setShowTrainMetrics] = useState(false);
  const [showFormula, setShowFormula] = useState(false);
  const [showDiagnostics, setShowDiagnostics] = useState(false);
  const [showCVMetrics, setShowCVMetrics] = useState(true);
  const [searchQuery, setSearchQuery] = useState('');
  const [selectedModels, setSelectedModels] = useState<string[]>([]);
  const [metricFilteredIds, setMetricFilteredIds] = useState<string[] | null>(null);
  const [aggLevels, setAggLevels] = useState<AggregationLevel[]>(['month']);
  const [aggMetric, setAggMetric] = useState('smape');
  const [decimalPrecision, setDecimalPrecisionState] = useState<number>(getDecimalPrecision());

  // C1: Plot aggregation state
  const [plotAggregation, setPlotAggregation] = useState<PlotAggregation>('raw');

  // C4: Grouped analysis toggle
  const [groupedAnalysis, setGroupedAnalysis] = useState(false);

  // H3: Fullscreen modal state
  const [fullscreenChart, setFullscreenChart] = useState<'timeseries' | null>(null);

  // H4: Dynamic metric selector for slicers
  const [selectedSlicerMetrics, setSelectedSlicerMetrics] = useState<string[]>(
    ['test_smape', 'test_rsq', 'durbin_watson', 'max_p_value', 'test_rmse', 'max_vif']
  );

  // ---- NEW: Feature states ----

  // Task 2: Custom ranking state
  const [customRankingEnabled, setCustomRankingEnabled] = useState(false);
  const [customWeights, setCustomWeights] = useState<MetricWeight[]>([
    { metric: 'test_rmse', weight: 50 },
    { metric: 'test_rsq', weight: 30 },
    { metric: 'test_smape', weight: 20 },
  ]);

  // Dynamic metric constraints (replaces single p-value constraint)
  const [constraints, setConstraints] = useState<MetricConstraint[]>([]);
  const [constraintViolatorIds, setConstraintViolatorIds] = useState<string[]>([]);

  // Task 5: Grid view state
  const [gridViewActive, setGridViewActive] = useState(false);
  const [worstNFilter, setWorstNFilter] = useState<number>(0);

  // Navigation for grid view click-through
  const { navigateToModelDetails } = useNavigationStore();

  // Cross-tile filtering via global dashboard filter store
  const setFilterFromChart = useDashboardFilterStore((s) => s.setFilterFromChart);

  // Drill-down context
  const drillDown = useDrillDown();

  // Chart type selection for time series chart
  const [tsChartType, setTsChartType] = useState<ChartType>('line');

  // Sub-tab navigation (comparison / stacking)
  const [activeSubTab, setActiveSubTab] = useState<ComparisonSubTab>('comparison');

  // Summary view mode: table vs heatmap
  const [summaryViewMode, setSummaryViewMode] = useState<'table' | 'heatmap'>('table');

  // Deferral 4: per-group error breakdown controls (nested runs only)
  const [perGroupMetric, setPerGroupMetric] = useState<PerGroupMetric>('rmse');
  const [perGroupSplit, setPerGroupSplit] = useState<PerGroupSplit>('test');

  const handleDecimalChange = useCallback((val: string) => {
    const num = parseInt(val, 10);
    setDecimalPrecisionState(num);
    setDecimalPrecision(num);
  }, []);

  // ---- Task 2: Custom ranking computed ----
  const handleWeightChange = useCallback((index: number, field: 'metric' | 'weight', value: string | number) => {
    setCustomWeights((prev) => {
      const updated = [...prev];
      if (field === 'metric') {
        updated[index] = { ...updated[index], metric: value as string };
      } else {
        // Auto-normalize weights
        const newWeight = Math.max(0, Math.min(100, value as number));
        updated[index] = { ...updated[index], weight: newWeight };
        // Distribute remaining weight proportionally to others
        const total = updated.reduce((s, w) => s + w.weight, 0);
        if (total > 100) {
          const excess = total - 100;
          const otherTotal = total - newWeight;
          if (otherTotal > 0) {
            for (let i = 0; i < updated.length; i++) {
              if (i !== index) {
                updated[i] = {
                  ...updated[i],
                  weight: Math.max(0, updated[i].weight - (excess * updated[i].weight) / otherTotal),
                };
              }
            }
          }
        }
      }
      return updated;
    });
  }, []);

  const addWeightRow = useCallback(() => {
    if (customWeights.length >= 3) return;
    setCustomWeights((prev) => [...prev, { metric: 'test_mae', weight: 0 }]);
  }, [customWeights.length]);

  const removeWeightRow = useCallback((index: number) => {
    setCustomWeights((prev) => prev.filter((_, i) => i !== index));
  }, []);

  // ---- Task 5: Grid view helpers ----
  const isNestedRun = useMemo(() => {
    if (!activeResult) return false;
    const groups = activeResult.filterOptions?.groups ?? [];
    return groups.length >= 2;
  }, [activeResult]);

  // R1: interval-calibration data. Only fetched for a genuine server-backed run
  // (imported/client-only results have no calibration block). The panel is gated
  // on `calibrationAvailable` so it never renders a fabricated reliability curve.
  const calibrationJobId =
    activeResult && !activeResult.isImported ? activeResult.jobId : undefined;
  const { records: calibrationRecords, available: calibrationAvailable } =
    useIntervalCalibration(calibrationJobId);

  const handleGridGroupClick = useCallback((_group: string) => {
    // Navigate to model details filtered to this group
    navigateToModelDetails();
  }, [navigateToModelDetails]);

  /** Drill-down: navigate to Model Details tab with a specific model pre-selected */
  const handleDrillDown = useCallback((modelId: string) => {
    navigateToModelDetails(modelId);
  }, [navigateToModelDetails]);

  /** Cross-tile: when a point is clicked on the time series chart, update global filters */
  const handleTimeSeriesPointClick = useCallback((modelName: string, date: string | null) => {
    setFilterFromChart('comparison-timeseries', 'model', modelName);
    if (date) {
      setFilterFromChart('comparison-timeseries', 'date', date.split('T')[0]);
    }
  }, [setFilterFromChart]);

  const filterOptions = useMemo(() => {
    return getCascadedFilterOptions(filters) || {
      workflows: [], groups: [], models: [], modelTypes: [], modelGroups: [], splits: ['train', 'test'], years: [], months: [],
    };
  }, [getCascadedFilterOptions, filters, activeResult]);

  // Apply local filters first, then global filters on top
  const filteredOutputs = useMemo(() => {
    const localFiltered = getFilteredOutputs(filters);
    const afterGlobal = globalFilters.filterOutputs(localFiltered);
    return afterGlobal;
  }, [getFilteredOutputs, filters, globalFilters, activeResult]);
  // activeResult is a dependency because getRankedModels is a stable store
  // function. Without it, a result that arrives after the empty first render
  // (hydration, or a run finishing on this tab) leaves the summary at [].
  const allRankedModels = useMemo(() => {
    const ranked = getRankedModels(filters);
    if (!globalFilters.isActive) return ranked;
    return ranked.filter((m) => {
      if (globalFilters.selectedModels.length > 0 && !globalFilters.selectedModels.includes(m.model)) return false;
      if (globalFilters.groupFilter.length > 0 && m.group && !globalFilters.groupFilter.includes(m.group)) return false;
      return true;
    });
  }, [getRankedModels, filters, globalFilters, activeResult]);

  // What the ranks above count, in words, for the line over the podium and
  // the Summary Statistics caption. It is resolved from the same rows as the
  // ranks (activeResult: getFilteredStats is a stable store function).
  const rankingBasis = useMemo(
    () => resolveRankingBasis(getFilteredStats(filters)),
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [getFilteredStats, filters, activeResult],
  );

  // C4: Grouped analysis - average each model's groups into one series. The
  // rows keep the ranked model_id, so panels that match outputs to ranked
  // models (Metrics by Aggregation, Quick Compare, Model Analysis) still work.
  const effectiveOutputs = useMemo(
    () => (groupedAnalysis ? averageOutputsAcrossGroups(filteredOutputs) : filteredOutputs),
    [filteredOutputs, groupedAnalysis],
  );

  // Apply metric slicer filtering
  const afterMetricSlicerModels = useMemo(() => {
    if (!metricFilteredIds) return allRankedModels;
    return allRankedModels.filter((m) => metricFilteredIds.includes(m.model_id));
  }, [allRankedModels, metricFilteredIds]);

  // Filter out constraint violators entirely (not just greyed out)
  const rankedModels = useMemo(() => {
    if (constraintViolatorIds.length === 0) return afterMetricSlicerModels;
    return afterMetricSlicerModels.filter((m) => !constraintViolatorIds.includes(m.model_id));
  }, [afterMetricSlicerModels, constraintViolatorIds]);

  const profilerModels = useMemo(
    () => profilerModelsFromSelection(rankedModels, selectedModels),
    [rankedModels, selectedModels],
  );

  // The embedded leaderboard lists the same (model, group) rows as Summary
  // Statistics.
  const leaderboardScope = useMemo(
    () => new Set(rankedModels.map((m) => leaderboardScopeKey(m))),
    [rankedModels],
  );

  if (selectedModels.length > 0) {
    const validIds = new Set(rankedModels.map((m) => m.model_id));
    const cleaned = selectedModels.filter((id) => validIds.has(id));
    if (cleaned.length !== selectedModels.length) setSelectedModels(cleaned);
  }

  // Task 2: Compute composite scores when custom ranking is active
  const compositeScores = useMemo(() => {
    if (!customRankingEnabled || customWeights.length === 0) return undefined;
    return computeCompositeScores(rankedModels, customWeights);
  }, [customRankingEnabled, customWeights, rankedModels]);

  // B4: the 1-SE "Model Selection" panel was removed from Model Comparison
  // (roadmap Phase 3). The 1-SE rule's natural home is Tuning, where the
  // `selectByOneStdErr` util is shared (TU-C).

  // Task 5: Prepare grid view data
  const gridViewData = useMemo(() => {
    if (!gridViewActive || !isNestedRun || !activeResult) return null;

    const groups = activeResult.filterOptions?.groups ?? [];
    const groupData = groups.map((group) => {
      const groupOutputs = effectiveOutputs.filter((o) => o.group === group);
      // Use the first (best) model for this group
      const models = [...new Set(groupOutputs.map((o) => o.model_id))];
      const modelId = models[0] ?? '';

      const modelOutputs = groupOutputs.filter((o) => o.model_id === modelId);
      const testOutputs = modelOutputs.filter((o) => o.split === 'test');

      // Compute RMSE for this group
      let testRmse = Infinity;
      if (testOutputs.length > 0) {
        const residuals = testOutputs.map((o) => o.residuals);
        testRmse = Math.sqrt(residuals.reduce((s, r) => s + r * r, 0) / residuals.length);
      }

      return { group, modelId, outputs: modelOutputs, testRmse };
    });

    // Sort by RMSE for worst-N filter
    groupData.sort((a, b) => b.testRmse - a.testRmse);

    const filtered = worstNFilter > 0 ? groupData.slice(0, worstNFilter) : groupData;

    // Compute median and SD for color coding
    const allRmses = groupData.map((g) => g.testRmse).filter((r) => isFinite(r));
    const median = allRmses.length > 0 ? [...allRmses].sort((a, b) => a - b)[Math.floor(allRmses.length / 2)] : 0;
    const mean = allRmses.length > 0 ? allRmses.reduce((s, r) => s + r, 0) / allRmses.length : 0;
    const sd = allRmses.length > 0 ? Math.sqrt(allRmses.reduce((s, r) => s + (r - mean) ** 2, 0) / allRmses.length) : 0;

    return { groups: filtered, median, sd };
  }, [gridViewActive, isNestedRun, activeResult, effectiveOutputs, worstNFilter]);

  const handleMetricFilterChange = useCallback((filteredIds: string[]) => {
    setMetricFilteredIds(filteredIds);
  }, []);

  // Variable filter state bridge
  const handleVariableFilterStateChange = useCallback((varState: VariableFilterState) => {
    setFilters((prev) => ({
      ...prev,
      selectedVariables: varState.selectedVariables,
      excludeVariables: varState.excludeVariables,
      variableFilterMode: varState.filterMode,
      includeContains: varState.includeContains,
      excludeContains: varState.excludeContains,
    }));
  }, []);

  const variableFilterState = useMemo<VariableFilterState>(() => ({
    selectedVariables: filters.selectedVariables || [],
    excludeVariables: filters.excludeVariables || [],
    filterMode: filters.variableFilterMode || 'ANY',
    includeContains: filters.includeContains ?? '',
    excludeContains: filters.excludeContains ?? '',
  }), [filters.selectedVariables, filters.excludeVariables, filters.variableFilterMode, filters.includeContains, filters.excludeContains]);

  // Aggregated data (one per selected level) - filtered to only models in the summary table
  const aggregatedDataByLevel = useMemo(() => {
    const levels = aggLevels.length > 0 ? aggLevels : (['month'] as AggregationLevel[]);
    const rankedModelIds = new Set(rankedModels.map((m) => m.model_id));
    const filteredForAgg = effectiveOutputs.filter((o) => rankedModelIds.has(o.model_id));
    return levels.map((level) => ({
      level,
      data: aggregateByPeriod(filteredForAgg, level, aggMetric),
    }));
  }, [aggregateByPeriod, effectiveOutputs, aggLevels, aggMetric, rankedModels]);

  // Current view state for save/load
  const currentViewState = useMemo<ViewState>(() => ({
    filters,
    selectedModels,
    aggLevels,
    aggMetric,
    showResiduals,
    showTrainMetrics,
    showFormula,
    showDiagnostics,
    showCVMetrics,
  }), [filters, selectedModels, aggLevels, aggMetric, showResiduals, showTrainMetrics, showFormula, showDiagnostics, showCVMetrics]);

  const handleLoadView = useCallback((state: ViewState) => {
    setFilters(state.filters);
    setSelectedModels(state.selectedModels);
    setAggLevels(state.aggLevels);
    setAggMetric(state.aggMetric);
    setShowResiduals(state.showResiduals);
    setShowTrainMetrics(state.showTrainMetrics);
    setShowFormula(state.showFormula);
    if (state.showDiagnostics !== undefined) setShowDiagnostics(state.showDiagnostics);
    if (state.showCVMetrics !== undefined) setShowCVMetrics(state.showCVMetrics);
  }, []);

  const handleFiltersChange = useCallback((updates: Partial<ModelFilters>) => {
    setFilters((prev) => ({ ...prev, ...updates }));
  }, []);

  const handleResetFilters = useCallback(() => {
    setFilters({
      workflows: [], groups: [], models: [], modelTypes: [], modelGroups: [], splits: [], years: [], months: [],
      selectedVariables: [], excludeVariables: [], variableFilterMode: 'ANY', includeContains: '', excludeContains: '',
    });
  }, []);

  const handleSelectModel = useCallback((modelId: string) => {
    setSelectedModels((prev) =>
      prev.includes(modelId) ? prev.filter((id) => id !== modelId) : [...prev, modelId]
    );
  }, []);

  const handleExportModelStats = useCallback(() => {
    if (rankedModels.length > 0) {
      exportModelComparisonToCSV(rankedModels, 'model_comparison');
    }
  }, [rankedModels]);

  const handleExportOutputs = useCallback(() => {
    if (effectiveOutputs.length > 0) {
      const exportData = effectiveOutputs.map(o => ({ ...o, coefficient: 0 }));
      exportOutputsToCSV(exportData as unknown as Parameters<typeof exportOutputsToCSV>[0], 'model_outputs');
    }
  }, [effectiveOutputs]);

  const handleExportCoefficients = useCallback(() => {
    if (activeResult?.coefficients && activeResult.coefficients.length > 0) {
      const exportData = activeResult.coefficients.map(c => ({
        variable: c.variable, coefficient: c.coefficient, std_error: c.std_error,
        p_value: c.p_value, vif: c.vif, model: c.model, wflow_id: c.wflow_id,
        group: c.group, model_id: c.model_id,
      }));
      exportCoefficientsToCSV(exportData, 'model_coefficients');
    }
  }, [activeResult]);

  // Mark results as viewed for onboarding progress (must be before early return to satisfy React hooks rules)
  useEffect(() => {
    if (activeResult) {
      useOnboardingStore.getState().completeMilestone('results_viewed');
    }
  }, [activeResult]);

  // Dev-only seam so Playwright can open Compare with a seeded result.
  // Vite drops this effect from production builds.
  useEffect(() => {
    if (!import.meta.env.DEV) return undefined;
    const host = window as Window & {
      __seedComparisonResult?: (result: unknown) => void;
    };
    host.__seedComparisonResult = (result) => {
      useResultsStore.getState().addResult(result as WorkflowResult);
    };
    return () => {
      delete host.__seedComparisonResult;
    };
  }, []);

  // Stacking is first-class; VITE_ENABLE_STACKING=0 remains an ops kill-switch only.
  const stackingFlag = String(import.meta.env.VITE_ENABLE_STACKING ?? '1').toLowerCase();
  const stackingEnabled = !['0', 'false', 'off', 'no'].includes(stackingFlag);

  if (!activeResult) {
    // Show loading state while hydration is in progress
    if (!hydrated) {
      return (
        <SectionSkeleton variant="comparison" label="Loading previous results" />
      );
    }

    return (
      <div className="space-y-6">
        <AsOfRunNotice
          runs={(results ?? []).map((run) => ({ id: run.id, name: run.name, asOf: run.asOf }))}
        />
        <NoRunEmptyState
          shows="This tab ranks the run's models and compares their metrics, coefficients and predictions."
          icon={GitCompare}
        />
      </div>
    );
  }

  const analysisModelId = selectedModels[0] ?? null;
  const selectedModelStats = analysisModelId
    ? rankedModels.find((m) => m.model_id === analysisModelId)
    : null;

  return (
    <div className="space-y-6">
      <RunIssuesBanner result={activeResult} />
      <AsOfRunNotice
        runs={(results ?? []).map((run) => ({ id: run.id, name: run.name, asOf: run.asOf }))}
      />
      {/* Sub-tab navigation: Comparison | Stacking (behind flag). Backtest is a
          dashboard tab of its own. */}
      <div className="flex items-center gap-1 border-b border-[var(--border-primary)]">
        {(
          [
            { key: 'comparison', label: 'Comparison' },
            ...(stackingEnabled ? [{ key: 'stacking', label: 'Stacking' } as const] : []),
          ] as ReadonlyArray<{ key: ComparisonSubTab; label: string }>
        ).map((tab) => (
          <button
            key={tab.key}
            onClick={() => setActiveSubTab(tab.key)}
            aria-current={activeSubTab === tab.key ? 'page' : undefined}
            className={`px-4 py-2 text-sm font-medium border-b-2 transition-colors ${
              activeSubTab === tab.key
                ? 'border-[var(--primary)] text-[var(--accent-text)]'
                : 'border-transparent text-[var(--muted)] hover:text-[var(--on-surface)]'
            }`}
          >
            {tab.label}
          </button>
        ))}
      </div>

      {/* Stacking sub-tab (first-class; ops kill-switch VITE_ENABLE_STACKING=0) */}
      {stackingEnabled && activeSubTab === 'stacking' && (
        <div data-testid="stacking-panel">
          <Suspense
            fallback={
              <div className="flex items-center justify-center py-12">
                <Loader2 className="w-6 h-6 text-[var(--accent-text)] animate-spin" />
              </div>
            }
          >
            <StackingPanel />
          </Suspense>
        </div>
      )}

      {/* Comparison sub-tab (existing content) */}
      {activeSubTab === 'comparison' && <>
      {/* Drill-down breadcrumb */}
      <DrillDownBreadcrumb
        stack={drillDown.stack}
        onNavigate={(idx) => idx < 0 ? drillDown.resetDrillDown() : drillDown.drillTo(idx)}
        rootLabel="All Models"
      />

      <FilterBar
        filters={filters}
        filterOptions={filterOptions}
        onFiltersChange={handleFiltersChange}
        onReset={handleResetFilters}
        modelCount={rankedModels.length}
        groupedAnalysis={groupedAnalysis}
        onGroupedAnalysisChange={setGroupedAnalysis}
      />

      {/* UX-3: Unified Metrics & Ranking Panel (metric selection + ranking weights + constraints) */}
      {allRankedModels.length > 0 && (
        <MetricsRankingPanel
          modelStats={allRankedModels}
          onFilterChange={handleMetricFilterChange}
          selectedMetrics={selectedSlicerMetrics}
          onSelectedMetricsChange={setSelectedSlicerMetrics}
          customWeights={customWeights}
          onWeightChange={handleWeightChange}
          onAddWeight={addWeightRow}
          onRemoveWeight={removeWeightRow}
          customRankingEnabled={customRankingEnabled}
          onCustomRankingEnabledChange={setCustomRankingEnabled}
          constraints={constraints}
          onConstraintsChange={setConstraints}
          rankedModels={afterMetricSlicerModels}
          onConstraintViolators={setConstraintViolatorIds}
          showCVMetrics={showCVMetrics}
        />
      )}

      {/* Variable Filters */}
      {activeResult.coefficients.length > 0 && (
        <VariableFilterPanel
          coefficients={activeResult.coefficients}
          onFilterChange={() => {/* Filtering handled via controlled state */}}
          filterState={variableFilterState}
          onFilterStateChange={handleVariableFilterStateChange}
          filteredModelIds={rankedModels.map((m) => m.model_id)}
        />
      )}

      {/* Quick Presets + Custom Views + Decimal Precision */}
      {allRankedModels.length > 0 && (
        <div className="flex items-center gap-4 flex-wrap">
          <QuickPresets
            models={allRankedModels}
            onApplyPreset={(ids) => setMetricFilteredIds(ids)}
          />
          <CustomViewManager
            currentState={currentViewState}
            onLoadView={handleLoadView}
          />
          <div className="flex items-center gap-2 ml-auto">
            <span
              className="text-xs text-[var(--text-muted)]"
              title="Decimal places for metric values on every dashboard tab"
            >
              Decimals (all tabs)
            </span>
            <Select
              aria-label="Decimal places for metric values on every dashboard tab"
              value={String(decimalPrecision)}
              onChange={handleDecimalChange}
              options={[
                { value: '0', label: '0' },
                { value: '1', label: '1' },
                { value: '2', label: '2' },
                { value: '3', label: '3' },
                { value: '4', label: '4' },
              ]}
              className="w-16"
            />
          </div>
        </div>
      )}

      {/* Winner Banner: top 3 models with medal icons */}
      {rankedModels.length > 0 && (
        <>
          <p className="text-xs text-[var(--text-muted)]" data-testid="ranking-basis-note">
            {describeRankingBasis(rankingBasis)}
          </p>
          <WinnerBanner models={rankedModels} onModelClick={handleDrillDown} />
        </>
      )}

      {/* C1: Time Series with Plot Aggregation + H3: Fullscreen + Task 5: Grid View toggle */}
      <CollapsiblePanel
        title="Model Comparison (Time Series)"
        icon={<LineChart className="w-5 h-5" />}
        badge={
          <div className="flex max-w-full flex-wrap items-center gap-2">
            {/* C1: Plot Aggregation selector */}
            <Select
              value={plotAggregation}
              onChange={(v) => setPlotAggregation(v as PlotAggregation)}
              options={PLOT_AGGREGATION_OPTIONS.map((o) => ({ value: o.value, label: o.label }))}
              className="w-28"
              aria-label="Time series plot aggregation period"
            />
            <Button variant="ghost" size="sm" onClick={handleExportOutputs} aria-label="Export outputs to CSV" title="Export outputs to CSV">
              <Download className="w-4 h-4 mr-1" />
              Export Data
            </Button>
            <span className="text-sm text-[var(--text-muted)]">Show Residuals</span>
            <Switch checked={showResiduals} onChange={setShowResiduals} size="sm" />
            {/* Task 5: Grid View toggle (only for nested runs) */}
            {isNestedRun && (
              <Button
                variant={gridViewActive ? 'primary' : 'ghost'}
                size="sm"
                onClick={() => setGridViewActive((v) => !v)}
                title="Small-multiples grid view (grouped data)"
              >
                <LayoutGrid className="w-4 h-4" />
              </Button>
            )}
            {/* Chart type selector */}
            <ChartTypeSelector
              options={['line', 'bar', 'scatter', 'area']}
              selected={tsChartType}
              onChange={setTsChartType}
            />
            {/* H3: Fullscreen button */}
            <Button variant="ghost" size="sm" onClick={() => setFullscreenChart('timeseries')} title="Focus mode">
              <Maximize2 className="w-4 h-4" />
            </Button>
          </div>
        }
      >
        {/* Task 5: Grid view or normal time series */}
        {gridViewActive && gridViewData ? (
          <div className="space-y-3">
            {/* Worst N filter */}
            <div className="flex items-center gap-2">
              <span className="text-xs text-[var(--text-muted)]">Worst N groups:</span>
              <Input
                type="number"
                value={worstNFilter || ''}
                onChange={(e) => setWorstNFilter(parseInt(e.target.value, 10) || 0)}
                placeholder="All"
                className="w-20 text-xs"
                min={0}
              />
              {worstNFilter > 0 && (
                <span className="text-xs text-[var(--text-muted)]">
                  Showing {gridViewData.groups.length} of {activeResult?.filterOptions?.groups?.length ?? 0} groups
                </span>
              )}
            </div>
            {/* Grid of mini charts */}
            <div className="ipad-portrait-stack ipad-landscape-bleed grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-3">
              {gridViewData.groups.map(({ group, outputs: groupOutputs, testRmse }) => {
                // Color code: green < median, amber = median +/- SD, red > median + SD
                let badgeColor = 'bg-[color-mix(in_srgb,var(--success)_20%,transparent)] text-[var(--success-text)]';
                if (isFinite(testRmse)) {
                  if (testRmse > gridViewData.median + gridViewData.sd) {
                    badgeColor = 'bg-[color-mix(in_srgb,var(--destructive)_20%,transparent)] text-[var(--destructive-text)]';
                  } else if (testRmse > gridViewData.median) {
                    badgeColor = 'bg-[color-mix(in_srgb,var(--warning)_20%,transparent)] text-[var(--warning-text)]';
                  }
                }

                const sortedOutputs = [...groupOutputs]
                  .filter((o) => o.date && !isNaN(new Date(o.date).getTime()))
                  .sort((a, b) => new Date(a.date!).getTime() - new Date(b.date!).getTime());

                return (
                  <button
                    type="button"
                    key={group}
                    className="ipad-portrait-full shell-hit block w-full min-w-0 text-left border border-[var(--border-primary)] rounded-lg p-2 cursor-pointer hover:border-[var(--accent-text)] transition-[border-color,transform] active:scale-[0.97]"
                    onClick={() => handleGridGroupClick(group)}
                    title={`Click to view details for ${group}`}
                    aria-label={`View details for ${group}`}
                  >
                    {sortedOutputs.length > 0 ? (
                      <Plot
                        data={[
                          {
                            x: sortedOutputs.map((o) => outputTimestamp(o.date) ?? ''),
                            y: sortedOutputs.map((o) => o.actuals),
                            type: 'scatter',
                            mode: 'lines',
                            name: 'Actuals',
                            line: { color: miniTokens.textMuted, width: 1 },
                            showlegend: false,
                          },
                          {
                            x: sortedOutputs.map((o) => outputTimestamp(o.date) ?? ''),
                            y: sortedOutputs.map((o) => o.fitted),
                            type: 'scatter',
                            mode: 'lines',
                            name: 'Fitted',
                            line: { color: miniTokens.colorway[1] ?? miniTokens.accent, width: 1.5 },
                            showlegend: false,
                          },
                        ]}
                        layout={{
                          paper_bgcolor: 'transparent',
                          plot_bgcolor: 'transparent',
                          margin: { t: 5, b: 20, l: 36, r: 5 },
                          xaxis: { showticklabels: false, showgrid: false },
                          yaxis: { showticklabels: true, gridcolor: miniTokens.grid, tickfont: { size: 10 } },
                          font: { color: miniTokens.textMuted, size: 10 },
                          hovermode: false,
                        }}
                        config={{ staticPlot: true, responsive: true }}
                        style={{ width: '100%', height: '120px' }}
                      />
                    ) : (
                      <div className="h-[120px] flex items-center justify-center text-xs text-[var(--text-muted)]">No data</div>
                    )}
                    <div className="flex items-center justify-between mt-1">
                      <span className="text-xs font-medium text-[var(--text-primary)] truncate max-w-[60%]">{group}</span>
                      <span className={`text-xs px-1.5 py-0.5 rounded font-mono ${badgeColor}`}>
                        RMSE: {isFinite(testRmse) ? testRmse.toFixed(2) : 'N/A'}
                      </span>
                    </div>
                  </button>
                );
              })}
            </div>
          </div>
        ) : (
          <>
            <TimeSeriesPlot
              outputs={effectiveOutputs}
              selectedModels={selectedModels}
              showResiduals={showResiduals}
              isDark={isDark}
              plotAggregation={plotAggregation}
              onPointClick={handleTimeSeriesPointClick}
            />
          </>
        )}
      </CollapsiblePanel>

      {/* H3: Fullscreen modal */}
      <FullscreenModal
        isOpen={fullscreenChart === 'timeseries'}
        onClose={() => setFullscreenChart(null)}
        title={showResiduals ? 'Residuals Over Time (Focus)' : 'Model Comparison (Focus)'}
      >
        <TimeSeriesPlot
          outputs={effectiveOutputs}
          selectedModels={selectedModels}
          showResiduals={showResiduals}
          isDark={isDark}
          plotAggregation={plotAggregation}
          fullHeight
          onPointClick={handleTimeSeriesPointClick}
        />
      </FullscreenModal>

      <CollapsiblePanel
        title="Summary Statistics"
        icon={<Table2 className="w-5 h-5" />}
        badge={
          <div className="flex max-w-full flex-wrap items-center gap-2">
            {/* Table / Heatmap toggle */}
            <div className="flex items-center rounded-md border border-[var(--border-primary)] overflow-hidden">
              <button
                onClick={() => setSummaryViewMode('table')}
                className={`px-2.5 py-1 text-xs flex items-center gap-1 transition-colors ${
                  summaryViewMode === 'table'
                    ? 'bg-[color-mix(in_srgb,var(--accent-text)_20%,transparent)] text-[var(--accent-text)]'
                    : 'text-[var(--text-muted)] hover:text-[var(--text-primary)]'
                }`}
                title="Table view"
              >
                <Table2 className="w-3.5 h-3.5" />
                Table
              </button>
              <button
                onClick={() => setSummaryViewMode('heatmap')}
                className={`px-2.5 py-1 text-xs flex items-center gap-1 transition-colors ${
                  summaryViewMode === 'heatmap'
                    ? 'bg-[color-mix(in_srgb,var(--accent-text)_20%,transparent)] text-[var(--accent-text)]'
                    : 'text-[var(--text-muted)] hover:text-[var(--text-primary)]'
                }`}
                title="Heatmap view"
              >
                <Grid3X3 className="w-3.5 h-3.5" />
                Heatmap
              </button>
            </div>
            <Button variant="ghost" size="sm" onClick={handleExportModelStats} aria-label="Export model comparison to CSV" title="Export model comparison to CSV">
              <Download className="w-4 h-4 mr-1" />
              Export
            </Button>
            {summaryViewMode === 'table' && (
              <>
                <div className="relative">
                  <Search className="absolute left-2 top-1/2 -translate-y-1/2 w-4 h-4 text-[var(--text-muted)]" />
                  <Input type="text" placeholder="Search models..." value={searchQuery} onChange={(e) => setSearchQuery(e.target.value)} className="pl-8 w-48" />
                </div>
                <div className="flex items-center gap-2">
                  <span className="text-xs text-[var(--text-muted)]">Train</span>
                  <Switch checked={showTrainMetrics} onChange={setShowTrainMetrics} size="sm" />
                </div>
                <div className="flex items-center gap-2">
                  <span className="text-xs text-[var(--text-muted)]">Formula</span>
                  <Switch checked={showFormula} onChange={setShowFormula} size="sm" />
                </div>
                <div className="flex items-center gap-2">
                  <span className="text-xs text-[var(--text-muted)]">Diagnostics</span>
                  <Switch checked={showDiagnostics} onChange={setShowDiagnostics} size="sm" />
                </div>
                <div className="flex items-center gap-2">
                  <span className="text-xs text-[var(--text-muted)]">CV</span>
                  <Switch checked={showCVMetrics} onChange={setShowCVMetrics} size="sm" />
                </div>
                {/* B4: the 1-SE "Model Selection" rule dropdown was removed here. */}
              </>
            )}
          </div>
        }
      >
        {rankedModels.length > 0 && (
          <p className="mb-2 text-xs text-[var(--text-muted)]" data-testid="summary-ranking-caption">
            {rankingBasis.caption}; lower is better.
          </p>
        )}
        {summaryViewMode === 'table' ? (
          <ModelSummaryTable
            modelStats={rankedModels}
            showTrainMetrics={showTrainMetrics}
            showFormula={showFormula}
            showDiagnostics={showDiagnostics}
            showCVMetrics={showCVMetrics}
            selectedModels={selectedModels}
            onSelectModel={handleSelectModel}
            isDark={isDark}
            searchQuery={searchQuery}
            compositeScores={compositeScores}
            compositeLabel={compositeScores ? describeCompositeWeights(customWeights) : undefined}
            oneStdErrModelId={null}
            constraintViolatorIds={[]}
            onDrillDown={handleDrillDown}
          />
        ) : (
          <MetricHeatmap
            models={rankedModels}
            onModelClick={handleDrillDown}
          />
        )}
      </CollapsiblePanel>

      {/* Model Leaderboard: the run's rows ranked on test metrics, with the
          Pareto front and desirability scoring. It lists the rows the
          filters, slicers and constraints above leave in view (the same rows
          as Summary Statistics), plus its own group filter and search. The
          run issues banner above already covers it. */}
      {activeResult.modelStats.length > 0 && (
        <Suspense fallback={<SectionSkeleton variant="leaderboard" label="Loading leaderboard" />}>
          <ModelLeaderboard embedded scopeKeys={leaderboardScope} />
        </Suspense>
      )}

      {/* Pairwise significance: whether one model's test-split errors are
          significantly smaller than another's (Diebold-Mariano), computed by
          the backend for the run's job. An imported result has no job there. */}
      {!activeResult.isImported && activeResult.jobId && (
        <SignificancePanel key={activeResult.jobId} jobId={activeResult.jobId} />
      )}

      <CollapsiblePanel
        title="Metrics by Aggregation"
        icon={<BarChart3 className="w-5 h-5" />}
        defaultOpen={false}
        badge={
          <div className="flex items-center gap-2">
            <Select value={aggMetric} onChange={setAggMetric} options={METRICS} className="w-32" aria-label="Aggregation metric" />
            <MultiSelect
              options={AGGREGATION_LEVELS.map((a) => ({ value: a.value, label: a.label }))}
              value={aggLevels}
              onChange={(v) => setAggLevels(v as AggregationLevel[])}
              placeholder="Select levels..."
              compact
              className="w-48"
            />
          </div>
        }
      >
        {aggregatedDataByLevel.map(({ level, data }) => (
          <div key={level} className="mb-4 last:mb-0">
            {aggregatedDataByLevel.length > 1 && (
              <h4 className="text-sm font-medium text-[var(--text-secondary)] mb-2">
                {AGGREGATION_LEVELS.find((a) => a.value === level)?.label || level}
              </h4>
            )}
            <MetricsByAggregationSection aggregatedData={data} modelStats={rankedModels} metric={aggMetric} isDark={isDark} />
          </div>
        ))}
      </CollapsiblePanel>

      {/* Deferral 4: Per-group error breakdown (nested runs only). Every bar is a
          real per-(model, group) metric already in the payload — no fabrication. */}
      {isNestedRun && (
        <CollapsiblePanel
          title="Per-Group Error Analysis"
          icon={<Layers className="w-5 h-5" />}
          defaultOpen={false}
          badge={
            <div className="flex items-center gap-2">
              <Select
                value={perGroupMetric}
                onChange={(v) => setPerGroupMetric(v as PerGroupMetric)}
                options={METRICS}
                className="w-28"
                aria-label="Per-group error metric"
              />
              <Select
                value={perGroupSplit}
                onChange={(v) => setPerGroupSplit(v as PerGroupSplit)}
                options={[
                  { value: 'test', label: 'Test' },
                  { value: 'train', label: 'Train' },
                ]}
                aria-label="Per-group error split"
                className="w-24"
              />
            </div>
          }
        >
          <PerGroupErrorChart
            models={rankedModels}
            metric={perGroupMetric}
            split={perGroupSplit}
            isDark={isDark}
          />
        </CollapsiblePanel>
      )}

      {/* R1: Interval calibration (reliability diagram). Gated on REAL data —
          only shown when the run computed prediction intervals and the backend
          emitted yardstick coverage metrics. Every point is empirical coverage
          vs nominal; nothing is fabricated. */}
      {calibrationAvailable && calibrationRecords.length > 0 && (
        <CollapsiblePanel
          title="Interval Calibration"
          icon={<Activity className="w-5 h-5" />}
          defaultOpen={false}
        >
          <CalibrationChart records={calibrationRecords} isDark={isDark} />
        </CollapsiblePanel>
      )}

      {calibrationJobId && profilerModels.length >= 2 && (
        <CollapsiblePanel
          title="Prediction profiler"
          icon={<SlidersHorizontal className="w-5 h-5" />}
          defaultOpen
        >
          <CompareProfiler workflowId={calibrationJobId} models={profilerModels} />
        </CollapsiblePanel>
      )}

      {/* H7: Quick Compare expanded to 5 models */}
      {selectedModels.length >= 2 && selectedModels.length <= 5 && (
        <CollapsiblePanel
          title={`Quick Compare (${selectedModels.length} models)`}
          icon={<GitCompare className="w-5 h-5" />}
          badge={
            <Button variant="ghost" size="sm" onClick={() => setSelectedModels([])}>
              Clear Selection
            </Button>
          }
        >
          <QuickComparePanel
            models={rankedModels.filter((m) => selectedModels.includes(m.model_id))}
            outputs={effectiveOutputs}
            coefficients={activeResult.coefficients}
            isDark={isDark}
          />
        </CollapsiblePanel>
      )}

      {analysisModelId && (
        <CollapsiblePanel
          title={`Model Analysis: ${selectedModelStats?.model || analysisModelId}`}
          icon={<Activity className="w-5 h-5" />}
          badge={
            <div className="flex items-center gap-2">
              <Button variant="ghost" size="sm" onClick={handleExportCoefficients} aria-label="Export coefficients to CSV" title="Export coefficients to CSV">
                <Download className="w-4 h-4 mr-1" />
                Export Coefficients
              </Button>
              <Button variant="ghost" size="sm" onClick={() => setSelectedModels([])}>
                Clear Selection
              </Button>
            </div>
          }
        >
          <ModelAnalysisSection
            modelId={analysisModelId}
            outputs={effectiveOutputs}
            coefficients={activeResult.coefficients}
            stats={activeResult.stats}
            isDark={isDark}
            groupFilter={filters.groups}
            jobId={calibrationJobId}
            compareModels={profilerModels}
          />
        </CollapsiblePanel>
      )}

      </>}
    </div>
  );
}
