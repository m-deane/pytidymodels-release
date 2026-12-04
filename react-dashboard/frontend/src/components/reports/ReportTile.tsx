/**
 * ReportTile Component
 * Renders a single configurable report tile within the tile grid.
 * Supports 8 tile types: metric_card, chart, table, text, model_summary,
 * filter, slicer, scenario.
 *
 * Every tile reads the active result through `useReportData`, which applies
 * the report's filters and resolves which group a single-fit tile describes
 * (see reportScope.ts). Every chart is a Plotly chart at a fixed height.
 */

import { useMemo, useCallback, useEffect, type ReactNode } from 'react';
import { motion } from 'framer-motion';
import { SafePlot } from '../charts/SafePlot';
import {
  X,
  GripVertical,
  Maximize2,
  Minimize2,
  BarChart3,
  Table2,
  FileText,
  Activity,
  TrendingUp,
  Settings2,
  Filter,
  SlidersHorizontal,
  ChevronLeft,
  ChevronRight,
} from 'lucide-react';
import { clsx } from 'clsx';
import type { ReportTile as ReportTileType, TileSize } from '../../store/reportTileStore';
import { useResultsStore } from '../../store/resultsStore';
import { useWorkflowStore } from '../../store/workflowStore';
import {
  REPORTS_GROUP_FILTER_ID,
  applyFiltersToCoefficients,
  applyFiltersToModelStats,
  applyFiltersToOutputs,
  useReportFilterStore,
  type ReportFilter,
} from '../../store/reportFilterStore';
import { useThemeStore } from '../../store/themeStore';
import { useContainerWidth } from '../../hooks/useContainerWidth';
import { ForecastActualsChart } from '../charts/ForecastActualsChart';
import { CoefficientForestPlot } from '../charts/CoefficientForestPlot';
import { QQPlotChart } from '../charts/QQPlotChart';
import { ACFPACFPlot } from '../charts/ACFPACFPlot';
import { CorrelationHeatmap } from '../charts/FeatureCharts';
import { ChartEmptyState } from '../charts/ChartEmptyState';
import { ChartFigure } from '../charts/ChartFigure';
import { MODEBAR_MARGIN_TOP, cardPlotConfig, plotTheme } from '../charts/plotTheme';
import { deepMergeLayout } from '../charts/plotlyTheme';
import type { CoefficientRow, ModelStats, OutputRow, WorkflowResult } from '../../types/modelResults';
import {
  isFeatureImportanceSet,
  isUngroupedLabel,
  selectModelCoefficients,
} from '../../features/dashboard/modelDetailsHelpers';
import {
  createChartRegistry,
  type ChartRegistry,
  type ChartRegistryEntry,
  type RequiredSource,
} from './chartRegistry';
import {
  MAX_TABLE_ROWS,
  cutNote,
  fitNote,
  groupLabel,
  modelIdsIn,
  modelLabeller,
  resolveScope,
  rowsInScopeGroup,
  type ReportScope,
} from './reportScope';
import {
  actualVsFittedFigure,
  correlationPairs,
  distributionFigure,
  featureImportanceFigure,
  featureImportanceRows,
  finiteResiduals,
  groupedComparisonFigure,
  metricHeatmapFigure,
  missingValuesFigure,
  modelBarFigure,
  podiumFigure,
  residualHistogramFigure,
  residualsVsFittedFigure,
  timeSeriesFigure,
  topCorrelationsFigure,
  type TileFigure,
} from './tileFigures';
import { useDatasetProfile, type DatasetProfile } from './datasetProfile';
import { ScenarioTileContent } from './ScenarioTile';
import { outputDay } from '../../utils/outputDates';
import { formatMda, isMdaMetric } from '../../utils/metricCalculations';

// ============================================
// Report data: the active result under the report's filters
// ============================================

interface ReportData {
  result: WorkflowResult;
  outputs: OutputRow[];
  stats: ModelStats[];
  coefficients: CoefficientRow[];
  scope: ReportScope;
  /** Display name of a model id. */
  label: (modelId: string) => string;
}

const NO_COEFFICIENTS: CoefficientRow[] = [];
const NO_GROUPS: string[] = [];

let lastReportData: { result: WorkflowResult; filters: Record<string, ReportFilter>; data: ReportData } | null = null;

/** One pass for every tile of the report: the same (result, filters) pair returns the same object. */
function reportDataFor(result: WorkflowResult, filters: Record<string, ReportFilter>): ReportData {
  if (lastReportData && lastReportData.result === result && lastReportData.filters === filters) {
    return lastReportData.data;
  }
  const outputs = applyFiltersToOutputs(filters, result.outputs);
  const stats = applyFiltersToModelStats(filters, result.modelStats);
  const coefficients = applyFiltersToCoefficients(filters, result.coefficients ?? NO_COEFFICIENTS);
  const scope = resolveScope(stats, outputs, result.filterOptions?.groups ?? NO_GROUPS);
  const label = modelLabeller([
    ...result.modelStats,
    ...(result.coefficients ?? NO_COEFFICIENTS),
    // A result without model rows still names its models on the output rows.
    ...(result.modelStats.length === 0 ? result.outputs : []),
  ]);
  const data: ReportData = { result, outputs, stats, coefficients, scope, label };
  lastReportData = { result, filters, data };
  return data;
}

/**
 * The active result with the report's filters applied. The hook subscribes to
 * the filter values themselves, so a filter change redraws every tile.
 */
function useReportData(): ReportData | null {
  const activeResult = useResultsStore((s) => s.getActiveResult());
  const filters = useReportFilterStore((s) => s.filters);
  return useMemo(
    () => (activeResult ? reportDataFor(activeResult, filters) : null),
    [activeResult, filters],
  );
}

interface ScopedFit {
  /** Output rows of one model in the scope group. */
  rows: OutputRow[];
  modelId: string | null;
  note: string | null;
}

/** The fit a single-fit tile describes: the first model with rows in the scope group. */
function scopedFit(data: ReportData): ScopedFit {
  const inGroup = rowsInScopeGroup(data.outputs, data.scope);
  const modelIds = modelIdsIn(inGroup);
  const modelId = modelIds[0] ?? null;
  if (modelId === null) return { rows: [], modelId: null, note: null };
  return {
    rows: inGroup.filter((row) => row.model_id === modelId),
    modelId,
    note: fitNote(data.scope, data.label(modelId), modelIds.length),
  };
}

interface ScopedCoefficients {
  rows: CoefficientRow[];
  modelId: string | null;
  note: string | null;
}

const hasDriver = (row: CoefficientRow) =>
  typeof row.coefficient === 'number' &&
  Number.isFinite(row.coefficient) &&
  !/^(intercept|\(intercept\)|const|_cons)$/i.test(String(row.variable ?? '').trim());

/** Coefficient rows of the first model that has a usable row in the scope group. */
function scopedCoefficients(data: ReportData): ScopedCoefficients {
  const modelIds = modelIdsIn(data.coefficients);
  for (const modelId of modelIds) {
    const selection = selectModelCoefficients(
      data.coefficients,
      modelId,
      data.scope.group ?? undefined,
      data.scope.grouped,
    );
    if (!selection.rows.some(hasDriver)) continue;
    const parts = [modelIds.length > 1 ? `${data.label(modelId)} · 1 of ${modelIds.length} models` : data.label(modelId)];
    if (selection.groupLabel) {
      parts.push(selection.groupLabel === data.scope.group && data.scope.groupNote ? data.scope.groupNote : selection.groupLabel);
    }
    return { rows: selection.rows, modelId, note: parts.join(' · ') };
  }
  return { rows: [], modelId: null, note: null };
}

/** Model rows a ranking tile compares: the fits of the scope group. */
function scopedStats(data: ReportData): ModelStats[] {
  return rowsInScopeGroup(data.stats, data.scope);
}

const metricValue = (row: ModelStats, field: string): number | null => {
  const value = (row as unknown as Record<string, unknown>)[field];
  return typeof value === 'number' && Number.isFinite(value) ? value : null;
};

function bestByTestRmse(rows: ModelStats[]): ModelStats | null {
  if (rows.length === 0) return null;
  return [...rows].sort(
    (a, b) => (metricValue(a, 'test_rmse') ?? Infinity) - (metricValue(b, 'test_rmse') ?? Infinity),
  )[0];
}

/** Small print under a tile: which fit it shows and what was left out. */
function TileNote({ children }: { children: ReactNode }) {
  if (!children) return null;
  return (
    <p data-testid="tile-note" className="mt-1.5 text-xs leading-snug text-[var(--text-muted)]">
      {children}
    </p>
  );
}

/**
 * Card metrics read against a reference value, not ranked: Durbin-Watson is
 * best at 2, so neither the lowest nor the highest fit is the one to headline.
 */
const UNRANKED_CARD_METRICS = new Set(['durbin_watson']);

const joinNotes = (...notes: Array<string | null | undefined>): string =>
  notes.filter((note): note is string => !!note).join(' · ');

// ============================================
// Tile Content Renderers
// ============================================

/** A metric card's number. An MDA is always a percentage, whatever format the tile was saved with. */
function cardValue(metric: string, value: number, format: string | undefined): string {
  if (isMdaMetric(metric)) return formatMda(value);
  return format === 'percent' ? `${(value * 100).toFixed(1)}%` : value.toFixed(4);
}

function MetricCardContent({ tile }: { tile: ReportTileType }) {
  const data = useReportData();
  const { metric, format, higherIsBetter } = tile.config;

  const { value, label, note } = useMemo(() => {
    if (!data || !metric) {
      return { value: '--', label: metric || 'N/A', note: null as string | null };
    }
    const stats = scopedStats(data);
    const groupNote = data.scope.groupNote;

    if (metric === 'best_model') {
      const best = bestByTestRmse(stats);
      return {
        value: best ? data.label(best.model_id) : '--',
        label: 'Best Model',
        note: best ? joinNotes('lowest test RMSE', groupNote) : null,
      };
    }

    const candidates = stats
      .map((row) => ({ row, value: metricValue(row, metric) }))
      .filter((entry): entry is { row: ModelStats; value: number } => entry.value !== null);
    const metricName = metric.replace(/_/g, ' ').toUpperCase();
    if (candidates.length === 0) return { value: '--', label: metricName, note: null };

    if (UNRANKED_CARD_METRICS.has(metric)) {
      // The fit the single-fit tiles of the report describe, so the card and
      // the residual charts beside it are about the same model.
      const fitId = scopedFit(data).modelId;
      const shown = candidates.find((entry) => entry.row.model_id === fitId) ?? candidates[0];
      return {
        value: cardValue(metric, shown.value, format),
        label: metricName,
        note: fitNote(data.scope, data.label(shown.row.model_id), modelIdsIn(candidates.map((c) => c.row)).length),
      };
    }

    const best = candidates.reduce((a, b) =>
      (higherIsBetter ? b.value > a.value : b.value < a.value) ? b : a,
    );
    const formatted = cardValue(metric, best.value, format);
    const which =
      candidates.length > 1
        ? `${data.label(best.row.model_id)} · ${higherIsBetter ? 'highest' : 'lowest'} of ${candidates.length} models`
        : data.label(best.row.model_id);
    return { value: formatted, label: metricName, note: joinNotes(which, groupNote) };
  }, [data, metric, format, higherIsBetter]);

  return (
    <div className="flex flex-col items-center justify-center h-full min-h-[80px] text-center">
      <div className="text-2xl font-bold text-[var(--text-primary)] truncate max-w-full">
        {value}
      </div>
      <div className="text-xs text-[var(--text-muted)] mt-1 uppercase tracking-wide">
        {label}
      </div>
      <TileNote>{note}</TileNote>
    </div>
  );
}

// ============================================
// Chart frame
// ============================================

/** Plot height by tile size, in px. A fixed number: a tile body has no height of its own. */
const TILE_PLOT_HEIGHT: Record<TileSize, number> = { small: 220, medium: 260, large: 340, full: 340 };

/**
 * The shared forecast chart puts its legend under the x-axis title; below this
 * height the two overlap.
 */
const FORECAST_PLOT_HEIGHT = 400;

/**
 * Tile width (px) below which a chart has no room for cell numbers or long
 * labels (a phone, or a small tile). Unmeasured (0) counts as wide.
 */
const NARROW_TILE_WIDTH = 520;
const isNarrowTile = (width: number) => width > 0 && width < NARROW_TILE_WIDTH;

/** Columns of the correlation heatmap in a narrow tile. */
const NARROW_HEATMAP_COLUMNS = 8;

/** Charts that carry a legend under the plot need the taller frame even in a small tile. */
const MIN_LEGEND_PLOT_HEIGHT = 260;

/** A tile-scoped Plotly figure at the tile's fixed height, with its note line. */
function TilePlot({
  tile,
  figure,
  label,
  note,
}: {
  tile: ReportTileType;
  figure: TileFigure;
  label: string;
  note?: string | null;
}) {
  const isDark = useThemeStore((s) => s.theme === 'dark');
  const height = TILE_PLOT_HEIGHT[tile.size];
  const layout = useMemo(
    () =>
      deepMergeLayout(
        {
          // No animated transition: a filter change swaps the whole figure, and a
          // tile removed mid-animation would leave Plotly a frame to draw on nothing.
          ...plotTheme(isDark, {
            legend: 'none',
            reducedMotion: true,
            margin: { l: 56, r: 16, t: MODEBAR_MARGIN_TOP, b: 44 },
          }),
          paper_bgcolor: 'transparent',
          plot_bgcolor: 'transparent',
          height,
        },
        figure.layout,
      ),
    [isDark, height, figure.layout],
  );
  return (
    <div>
      <ChartFigure label={label} summary={figure.summary}>
        <SafePlot
          data={figure.data}
          layout={layout}
          config={cardPlotConfig()}
          style={{ width: '100%', height }}
        />
      </ChartFigure>
      <TileNote>{joinNotes(note, figure.note)}</TileNote>
    </div>
  );
}

/**
 * Tile-chart empty state. Every "nothing to draw" case goes through the shared
 * <ChartEmptyState> with the "No data for {label}" wording.
 */
function ChartPlaceholder({ label, reason }: { label: string; reason?: string }) {
  return (
    <ChartEmptyState
      message={`No data for ${label}`}
      reason={reason}
      height={120}
      icon={BarChart3}
    />
  );
}

// ============================================
// Chart Variant Renderers: one fit
// ============================================

function ForecastVsActualsChart() {
  // The same <ForecastActualsChart> as Model Details and Model Comparison,
  // given the rows of one group so each series has one point per date.
  const data = useReportData();
  const isDark = useThemeStore((s) => s.theme === 'dark');
  const rows = useMemo(() => (data ? rowsInScopeGroup(data.outputs, data.scope) : []), [data]);

  if (!data || rows.length === 0) {
    return <ChartPlaceholder label="Forecast vs Actuals" />;
  }
  return (
    <div>
      <ForecastActualsChart
        outputs={rows}
        isDark={isDark}
        height={FORECAST_PLOT_HEIGHT}
      />
      <TileNote>{data.scope.groupNote}</TileNote>
    </div>
  );
}

/** A single-fit tile whose figure comes from the fit's output rows. */
function FitFigureChart({
  tile,
  label,
  build,
}: {
  tile: ReportTileType;
  label: string;
  build: (rows: OutputRow[]) => TileFigure | null;
}) {
  const data = useReportData();
  const { figure, note } = useMemo(() => {
    if (!data) return { figure: null, note: null };
    const fit = scopedFit(data);
    return { figure: build(fit.rows), note: fit.note };
  }, [data, build]);

  if (!figure) return <ChartPlaceholder label={label} />;
  return <TilePlot tile={tile} figure={figure} label={label} note={note} />;
}

function ResidualHistogramChart({ tile }: { tile: ReportTileType }) {
  return <FitFigureChart tile={tile} label="Residual Histogram" build={residualHistogramFigure} />;
}

function ActualVsFittedScatterChart({ tile }: { tile: ReportTileType }) {
  return <FitFigureChart tile={tile} label="Actual vs Fitted" build={actualVsFittedFigure} />;
}

function ResidualsVsFittedChart({ tile }: { tile: ReportTileType }) {
  return <FitFigureChart tile={tile} label="Residuals vs Fitted" build={residualsVsFittedFigure} />;
}

function TimeSeriesOverviewChart({ tile }: { tile: ReportTileType }) {
  return <FitFigureChart tile={tile} label="Time Series Overview" build={timeSeriesFigure} />;
}

function ResidualQQChart({ tile }: { tile: ReportTileType }) {
  // The same <QQPlotChart> as Data Exploration, on the fit's residuals.
  const data = useReportData();
  const { rows, note } = useMemo(() => {
    if (!data) return { rows: [] as Array<Record<string, unknown>>, note: null };
    const fit = scopedFit(data);
    return { rows: finiteResiduals(fit.rows).map((residuals) => ({ residuals })), note: fit.note };
  }, [data]);

  if (rows.length < 3) return <ChartPlaceholder label="Q-Q Plot" />;
  return (
    <div>
      <QQPlotChart data={rows} column="residuals" height={TILE_PLOT_HEIGHT[tile.size]} />
      <TileNote>{note}</TileNote>
    </div>
  );
}

function AcfPlotChart({ tile }: { tile: ReportTileType }) {
  // The same <ACFPACFPlot> as Model Details. Autocorrelation needs one series
  // in time order, so the tile passes one fit's dated rows.
  const data = useReportData();
  const { rows, modelId, note } = useMemo(() => {
    if (!data) return { rows: [] as OutputRow[], modelId: null as string | null, note: null as string | null };
    const fit = scopedFit(data);
    const usable = fit.rows.filter(
      (row) =>
        typeof row.residuals === 'number' &&
        Number.isFinite(row.residuals) &&
        !!row.date &&
        !Number.isNaN(new Date(row.date).getTime()),
    );
    return { rows: usable, modelId: fit.modelId, note: fit.note };
  }, [data]);

  const constant = rows.length > 0 && rows.every((row) => row.residuals === rows[0].residuals);
  if (!modelId || rows.length < 5 || constant) {
    return <ChartPlaceholder label="ACF Plot" />;
  }
  return (
    <div>
      <ACFPACFPlot outputs={rows} modelId={modelId} height={TILE_PLOT_HEIGHT[tile.size]} />
      <TileNote>{note}</TileNote>
    </div>
  );
}

function modelTypeOf(data: ReportData, modelId: string | null, rows: CoefficientRow[]): string | undefined {
  const stat = data.result.modelStats.find((row) => row.model_id === modelId);
  return stat?.model_type ?? stat?.model ?? rows[0]?.model;
}

function CoefficientForestChart({ tile }: { tile: ReportTileType }) {
  // The same <CoefficientForestPlot> as Model Details, on one fit's rows.
  const data = useReportData();
  const isDark = useThemeStore((s) => s.theme === 'dark');
  const fit = useMemo(() => (data ? scopedCoefficients(data) : null), [data]);

  if (!data || !fit || fit.rows.length === 0) {
    return <ChartPlaceholder label="Coefficient Forest Plot" />;
  }
  const importance = isFeatureImportanceSet(fit.rows, modelTypeOf(data, fit.modelId, fit.rows));
  return (
    <div>
      <CoefficientForestPlot
        coefficients={fit.rows}
        isDark={isDark}
        height={Math.max(TILE_PLOT_HEIGHT[tile.size], MIN_LEGEND_PLOT_HEIGHT)}
        title=""
        kind={importance ? 'importance' : 'coefficient'}
      />
      <TileNote>{fit.note}</TileNote>
    </div>
  );
}

function FeatureImportanceChart({ tile }: { tile: ReportTileType }) {
  const data = useReportData();
  const { figure, note } = useMemo(() => {
    if (!data) return { figure: null, note: null };
    const fit = scopedCoefficients(data);
    const importance = isFeatureImportanceSet(fit.rows, modelTypeOf(data, fit.modelId, fit.rows));
    return { figure: featureImportanceFigure(fit.rows, importance), note: fit.note };
  }, [data]);

  if (!figure) return <ChartPlaceholder label="Feature Importance" />;
  return <TilePlot tile={tile} figure={figure} label="Feature Importance" note={note} />;
}

function ShapSummaryChart() {
  // SHAP summary requires backend computation; show placeholder with message
  return (
    <div className="flex flex-col items-center justify-center h-full min-h-[120px] text-center px-4">
      <Activity className="w-8 h-8 text-[color-mix(in_srgb,var(--accent-text)_40%,transparent)] mb-2" />
      <p className="text-xs text-[var(--text-muted)]">
        SHAP summary requires running SHAP analysis from the SHAP tab first.
      </p>
    </div>
  );
}

// ============================================
// Chart Variant Renderers: several fits
// ============================================

function ModelComparisonBarChart({ tile }: { tile: ReportTileType }) {
  const data = useReportData();
  const dataField = tile.config.dataField || 'test_rmse';
  const figure = useMemo(
    () => (data ? modelBarFigure(data.stats, dataField, data.scope, data.label) : null),
    [data, dataField],
  );
  if (!figure) return <ChartPlaceholder label="Model Comparison" />;
  return <TilePlot tile={tile} figure={figure} label="Model Comparison" />;
}


function MetricHeatmapChart({ tile }: { tile: ReportTileType }) {
  const data = useReportData();
  const { ref, width } = useContainerWidth<HTMLDivElement>();
  const cellText = !isNarrowTile(width);
  const figure = useMemo(
    () => (data ? metricHeatmapFigure(data.stats, data.scope, data.label, { cellText }) : null),
    [data, cellText],
  );
  if (!figure) return <ChartPlaceholder label="Metric Heatmap" />;
  return (
    <div ref={ref}>
      <TilePlot tile={tile} figure={figure} label="Metric Heatmap" />
    </div>
  );
}

const DEFAULT_COMPARISON_METRICS = ['test_rmse', 'test_mae', 'test_rsq'];

function MetricComparisonGroupedChart({ tile }: { tile: ReportTileType }) {
  const data = useReportData();
  const selectedMetrics = tile.config.selectedMetrics || DEFAULT_COMPARISON_METRICS;
  const figure = useMemo(
    () => (data ? groupedComparisonFigure(data.stats, selectedMetrics, data.label) : null),
    [data, selectedMetrics],
  );
  if (!figure) return <ChartPlaceholder label="Grouped Metric Comparison" />;
  return <TilePlot tile={tile} figure={figure} label="Grouped Metric Comparison" />;
}

function WinnerPodiumChart({ tile }: { tile: ReportTileType }) {
  const data = useReportData();
  const figure = useMemo(() => (data ? podiumFigure(scopedStats(data), data.label) : null), [data]);
  if (!data || !figure) return <ChartPlaceholder label="Winner Podium" />;
  return <TilePlot tile={tile} figure={figure} label="Winner Podium" note={data.scope.groupNote} />;
}

// ============================================
// Chart Variant Renderers: the dataset
// ============================================

function DatasetLoading({ label }: { label: string }) {
  return (
    <div
      role="status"
      className="flex items-center justify-center min-h-[120px] text-sm text-[var(--text-muted)]"
    >
      Reading the dataset for {label}…
    </div>
  );
}

/** A dataset tile whose figure comes from the shared dataset profile. */
function ProfileFigureChart({
  tile,
  label,
  build,
  empty,
}: {
  tile: ReportTileType;
  label: string;
  build: (profile: DatasetProfile) => TileFigure | null;
  /** What to show when the profile has nothing for this chart. */
  empty?: (profile: DatasetProfile) => ReactNode;
}) {
  const { status, profile } = useDatasetProfile();
  const figure = useMemo(() => (profile ? build(profile) : null), [profile, build]);

  if (status === 'loading') return <DatasetLoading label={label} />;
  if (!profile) return <ChartPlaceholder label={label} />;
  if (!figure) return empty ? <>{empty(profile)}</> : <ChartPlaceholder label={label} />;
  return <TilePlot tile={tile} figure={figure} label={label} note={profile.sampleNote} />;
}

function DistributionHistogramChart({ tile }: { tile: ReportTileType }) {
  const columnName = tile.config.columnName;
  const build = useCallback(
    (profile: DatasetProfile) => distributionFigure(profile.columns.find((c) => c.name === columnName)),
    [columnName],
  );
  if (!columnName) {
    return <ChartPlaceholder label="Distribution Histogram" reason="Pick a column in the tile editor." />;
  }
  return <ProfileFigureChart tile={tile} label={`Distribution: ${columnName}`} build={build} />;
}

function TopCorrelationsChart({ tile }: { tile: ReportTileType }) {
  const { ref, width } = useContainerWidth<HTMLDivElement>();
  const compact = isNarrowTile(width);
  // Pair names run the width of the plot, at about 6.3 px a character.
  const labelChars = compact ? Math.floor((width - 36) / 6.3) : undefined;
  const build = useCallback(
    (profile: DatasetProfile) => topCorrelationsFigure(profile.correlation, { compact, labelChars }),
    [compact, labelChars],
  );
  return (
    <div ref={ref}>
      <ProfileFigureChart tile={tile} label="Top Correlations" build={build} />
    </div>
  );
}

function noMissingValues(profile: DatasetProfile) {
  return (
    <div className="flex flex-col items-center justify-center min-h-[120px] text-[var(--text-muted)] text-sm">
      <BarChart3 className="w-6 h-6 mb-2 opacity-30" />
      <span>No missing values found</span>
      <TileNote>{profile.sampleNote}</TileNote>
    </div>
  );
}

function MissingValuesChart({ tile }: { tile: ReportTileType }) {
  return (
    <ProfileFigureChart tile={tile} label="Missing Values" build={missingValuesFigure} empty={noMissingValues} />
  );
}

function CorrelationHeatmapChart({ tile }: { tile: ReportTileType }) {
  // The same <CorrelationHeatmap> as Data Exploration, fed from the profile.
  const { status, profile } = useDatasetProfile();
  const { ref, width } = useContainerWidth<HTMLDivElement>();
  const pairs = useMemo(() => correlationPairs(profile?.correlation), [profile]);

  if (status === 'loading') return <DatasetLoading label="Correlation Heatmap" />;
  if (!profile || !pairs) return <ChartPlaceholder label="Correlation Heatmap" />;
  const omitted = profile.correlation?.omitted.length ?? 0;
  // A narrow tile keeps the columns that correlate most, so the cells stay readable.
  const narrow = isNarrowTile(width) && pairs.shown > NARROW_HEATMAP_COLUMNS;
  const drawn = narrow ? NARROW_HEATMAP_COLUMNS : pairs.shown;
  return (
    <div ref={ref}>
      <CorrelationHeatmap
        data={pairs.pairs}
        title="Pearson correlation"
        topN={narrow ? NARROW_HEATMAP_COLUMNS : undefined}
        showValues={!isNarrowTile(width)}
        compact={isNarrowTile(width)}
        // Rotated column names sit under the grid, so a wide matrix needs the room.
        height={Math.max(TILE_PLOT_HEIGHT[tile.size], Math.min(720, 200 + 24 * drawn))}
      />
      <TileNote>
        {joinNotes(
          narrow
            ? `Showing the ${drawn} most correlated of ${pairs.total} columns`
            : cutNote(pairs.shown, pairs.total, 'columns'),
          isNarrowTile(width) ? 'Hover or tap a cell for its value and full column names' : null,
          omitted > 0
            ? `${omitted} numeric column${omitted === 1 ? '' : 's'} without a defined correlation left out`
            : null,
          profile.sampleNote,
        )}
      </TileNote>
    </div>
  );
}

// ============================================
// Chart Registry
// ============================================

/**
 * The single source of truth mapping every report-tile chart variant to its
 * renderer, the live dashboard tab it mirrors, and the data it requires. The
 * `Record<ChartVariant, …>` type forces exhaustiveness: a new variant added to
 * the union without an entry here fails to compile. ReportTile resolves every
 * chart variant THROUGH this object instead of a hand-maintained switch, so the
 * tile↔live-tab parity contract lives in exactly one place.
 *
 * Shared-component variants (`forecast_vs_actuals`, `coefficient_forest`,
 * `residual_qq`, `acf_plot`, `correlation_heatmap`) render the EXACT same
 * component the live tab does. The remaining tile-scoped variants are Plotly
 * figures built in tileFigures.ts and point back to the tab that owns the
 * full-fidelity version via `sourceTab`.
 */
const CHART_REGISTRY: ChartRegistry = createChartRegistry({
  // ---- Forecast (shared component, mirrors Model Details / Comparison) ----
  forecast_vs_actuals: {
    component: ForecastVsActualsChart,
    sourceTab: 'ModelDetails',
    requires: ['outputs'],
    label: 'Forecast vs Actuals',
  },
  // ---- Diagnostics (mirror Model Details) ----
  residual_histogram: {
    component: ResidualHistogramChart,
    sourceTab: 'ModelDetails',
    requires: ['outputs'],
    label: 'Residual Histogram',
  },
  residual_qq: {
    // Shared <QQPlotChart>.
    component: ResidualQQChart,
    sourceTab: 'ModelDetails',
    requires: ['outputs'],
    label: 'Q-Q Plot',
  },
  feature_importance: {
    component: FeatureImportanceChart,
    sourceTab: 'ModelDetails',
    requires: ['coefficients'],
    label: 'Feature Importance',
  },
  shap_summary: {
    // Server-computed; the component renders its own guidance message, so the
    // registry does not gate it on local data.
    component: ShapSummaryChart,
    sourceTab: 'ModelDetails',
    requires: ['none'],
    label: 'SHAP Summary',
  },
  actual_vs_fitted_scatter: {
    component: ActualVsFittedScatterChart,
    sourceTab: 'ModelDetails',
    requires: ['outputs'],
    label: 'Actual vs Fitted',
  },
  residuals_vs_fitted: {
    component: ResidualsVsFittedChart,
    sourceTab: 'ModelDetails',
    requires: ['outputs'],
    label: 'Residuals vs Fitted',
  },
  acf_plot: {
    // Shared <ACFPACFPlot> — identical to Model Details.
    component: AcfPlotChart,
    sourceTab: 'ModelDetails',
    requires: ['outputs'],
    label: 'ACF Plot',
  },
  coefficient_forest: {
    // Shared <CoefficientForestPlot> — identical to Model Details (CD-9).
    component: CoefficientForestChart,
    sourceTab: 'ModelDetails',
    requires: ['coefficients'],
    label: 'Coefficient Forest Plot',
  },
  // ---- Model Comparison ----
  model_comparison_bar: {
    component: ModelComparisonBarChart,
    sourceTab: 'ModelComparison',
    requires: ['modelStats'],
    label: 'Model Comparison',
  },
  metric_heatmap: {
    component: MetricHeatmapChart,
    sourceTab: 'ModelComparison',
    requires: ['modelStats'],
    label: 'Metric Heatmap',
  },
  metric_comparison_grouped: {
    component: MetricComparisonGroupedChart,
    sourceTab: 'ModelComparison',
    requires: ['modelStats'],
    label: 'Grouped Metric Comparison',
  },
  winner_podium: {
    component: WinnerPodiumChart,
    sourceTab: 'ModelComparison',
    requires: ['modelStats'],
    label: 'Winner Podium',
  },
  // ---- Data Exploration ----
  distribution_histogram: {
    // Needs the uploaded dataset; the component asks for a column when none is set.
    component: DistributionHistogramChart,
    sourceTab: 'DataExploration',
    requires: ['parsedData'],
    label: 'Distribution Histogram',
  },
  time_series_overview: {
    component: TimeSeriesOverviewChart,
    sourceTab: 'DataExploration',
    requires: ['outputs'],
    label: 'Time Series Overview',
  },
  correlation_heatmap: {
    // Shared <CorrelationHeatmap> — identical to Data Exploration.
    component: CorrelationHeatmapChart,
    sourceTab: 'DataExploration',
    requires: ['parsedData'],
    label: 'Correlation Heatmap',
  },
  top_correlations: {
    component: TopCorrelationsChart,
    sourceTab: 'DataExploration',
    requires: ['parsedData'],
    label: 'Top Correlations',
  },
  missing_values: {
    // Renders its own "No missing values found" state when the dataset is clean,
    // which is a result, not absent data.
    component: MissingValuesChart,
    sourceTab: 'DataExploration',
    requires: ['parsedData'],
    label: 'Missing Values',
  },
});

type SourceState = 'present' | 'filtered' | 'absent';

/**
 * Whether each data source a chart can require is there: `absent` when the run
 * or the dataset has none, `filtered` when the run has rows and the report's
 * filters leave none.
 */
function useSourceStates(tile: ReportTileType): Record<RequiredSource, SourceState> {
  const data = useReportData();
  const file = useWorkflowStore((s) => s.getSelectedFile());

  const of = (all: number, left: number): SourceState =>
    all === 0 ? 'absent' : left === 0 ? 'filtered' : 'present';

  return {
    none: 'present',
    outputs: data ? of(data.result.outputs.length, data.outputs.length) : 'absent',
    coefficients: data ? of(data.result.coefficients?.length ?? 0, data.coefficients.length) : 'absent',
    modelStats: data ? of(data.result.modelStats.length, data.stats.length) : 'absent',
    parsedData: file?.parsedData && file.parsedData.data.length > 0 ? 'present' : 'absent',
    columnName: tile.config.columnName ? 'present' : 'absent',
  };
}

function ChartContent({ tile }: { tile: ReportTileType }) {
  const variant = tile.config.chartVariant;
  // Legacy/undefined variants fall back to the model-comparison bar entry,
  // preserving prior behaviour while still flowing through the registry.
  const entry: ChartRegistryEntry =
    (variant && CHART_REGISTRY[variant]) || CHART_REGISTRY.model_comparison_bar;

  const states = useSourceStates(tile);
  const required = entry.requires.map((source) => states[source]);

  if (required.includes('absent')) {
    return <ChartPlaceholder label={entry.label} />;
  }
  if (required.includes('filtered')) {
    return <ChartPlaceholder label={`${entry.label} with the current filters`} />;
  }

  const ChartComponent = entry.component;
  return <ChartComponent tile={tile} />;
}

// ============================================
// Table Variant Renderers
// ============================================

interface TableModel {
  columns: string[];
  rows: Record<string, string>[];
  note?: string | null;
}

const EMPTY_TABLE: TableModel = { columns: [], rows: [] };

function cellText(value: unknown, digits = 4): string {
  if (typeof value === 'number' && Number.isFinite(value)) return value.toFixed(digits);
  if (typeof value === 'string' && value !== '') return value;
  return '--';
}

function TableView({ table, emptyText = 'No data available' }: { table: TableModel; emptyText?: string }) {
  if (table.rows.length === 0) {
    return (
      <div className="flex items-center justify-center h-full min-h-[80px] text-[var(--text-muted)] text-sm">
        {emptyText}
      </div>
    );
  }

  return (
    <div>
      <div className="overflow-auto max-h-[300px]">
        <table className="w-full text-xs">
          <thead>
            <tr className="border-b border-[var(--border-primary)]">
              {table.columns.map((col) => (
                <th
                  key={col}
                  className="px-2 py-1.5 text-left font-medium text-[var(--text-muted)] uppercase tracking-wider"
                >
                  {col.replace(/_/g, ' ')}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {table.rows.map((row, i) => (
              <tr key={i} className="border-b border-[var(--border-primary)] last:border-0">
                {table.columns.map((col) => (
                  <td key={col} className="px-2 py-1.5 text-[var(--text-primary)]">
                    {row[col]}
                  </td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <TileNote>{table.note}</TileNote>
    </div>
  );
}

/** Dataset Overview and Column Statistics, from the shared dataset profile. */
function DatasetTable({ variant }: { variant: 'dataset_overview' | 'column_statistics' }) {
  const { status, profile } = useDatasetProfile();

  const table = useMemo<TableModel>(() => {
    if (!profile) return EMPTY_TABLE;
    if (variant === 'dataset_overview') {
      const count = (kind: string) => profile.columns.filter((c) => c.kind === kind).length;
      return {
        columns: ['property', 'value'],
        rows: [
          { property: 'Total Rows', value: String(profile.rowsTotal) },
          { property: 'Total Columns', value: String(profile.columns.length) },
          { property: 'Numeric Columns', value: String(count('numeric')) },
          { property: 'Text Columns', value: String(count('text')) },
          { property: 'Total Missing', value: String(profile.columns.reduce((sum, c) => sum + c.missing, 0)) },
          { property: 'Date Range', value: profile.dateRange ?? '--' },
        ],
        note: profile.sampleNote,
      };
    }
    const shown = profile.columns.slice(0, MAX_TABLE_ROWS);
    return {
      columns: ['name', 'type', 'non_null', 'unique', 'mean', 'std', 'min', 'max'],
      rows: shown.map((c) => ({
        name: c.name,
        type: c.dtype,
        non_null: String(profile.rowsUsed - c.missing),
        unique: String(c.unique),
        mean: cellText(c.mean, 2),
        std: cellText(c.std, 2),
        min: cellText(c.min, 2),
        max: cellText(c.max, 2),
      })),
      note: joinNotes(cutNote(shown.length, profile.columns.length, 'columns'), profile.sampleNote),
    };
  }, [profile, variant]);

  if (status === 'loading') {
    return <DatasetLoading label={variant === 'dataset_overview' ? 'the overview' : 'column statistics'} />;
  }
  return <TableView table={table} />;
}

const FULL_COMPARISON_COLUMNS = [
  'model', 'test_rmse', 'test_mae', 'test_mape', 'test_smape', 'test_rsq', 'test_mda',
  'train_rmse', 'train_mae', 'train_rsq', 'cv_rmse', 'cv_mae', 'cv_rsq',
  'aic', 'bic', 'durbin_watson', 'n_obs_train', 'n_obs_test', 'n_params',
];

/**
 * The group labels of the rows a table lists. A table names the group in a
 * column when there are several, and in its note when there is one; an
 * ungrouped run has none.
 */
function distinctGroupLabels(rows: Array<{ group?: string | null }>, scope: ReportScope): string[] {
  if (!scope.grouped) return [];
  return [...new Set(rows.map((row) => groupLabel(row.group)))];
}

/** One row per fit: the model's display name, its group when groups differ, then the metrics. */
function fitsTable(data: ReportData, wanted: string[]): TableModel {
  const stats = data.stats;
  if (stats.length === 0) return EMPTY_TABLE;
  const groupsShown = distinctGroupLabels(stats, data.scope);
  const showGroup = groupsShown.length > 1;
  const columns = [...wanted];
  if (showGroup && !columns.includes('group')) {
    const at = columns.indexOf('model');
    columns.splice(at >= 0 ? at + 1 : 0, 0, 'group');
  }
  const shown = stats.slice(0, MAX_TABLE_ROWS);
  const rows = shown.map((stat) => {
    const row: Record<string, string> = {};
    for (const col of columns) {
      if (col === 'model') row[col] = data.label(stat.model_id);
      else if (col === 'group') row[col] = groupLabel(stat.group);
      else {
        const value = (stat as unknown as Record<string, unknown>)[col];
        row[col] = isMdaMetric(col) && typeof value === 'number' ? formatMda(value) : cellText(value);
      }
    }
    return row;
  });
  return {
    columns,
    rows,
    note: joinNotes(cutNote(shown.length, stats.length, 'fits'), showGroup ? null : groupsShown[0]),
  };
}

function resultTable(data: ReportData, tile: ReportTileType): TableModel {
  const variant = tile.config.tableVariant || 'metrics_summary';

  if (variant === 'residuals_table') {
    const fit = scopedFit(data);
    const usable = fit.rows.filter((o) => o.actuals != null && o.fitted != null);
    if (usable.length === 0) return EMPTY_TABLE;
    const shown = usable.slice(0, 20);
    return {
      columns: ['date', 'actuals', 'fitted', 'residuals'],
      rows: shown.map((o) => ({
        date: o.date ? String(o.date).slice(0, 10) : '--',
        actuals: cellText(o.actuals),
        fitted: cellText(o.fitted),
        residuals: cellText(o.residuals),
      })),
      note: joinNotes(fit.note, cutNote(shown.length, usable.length, 'rows')),
    };
  }

  if (variant === 'model_comparison_full') {
    // Only the columns that have a value for at least one fit.
    const available = FULL_COMPARISON_COLUMNS.filter(
      (key) =>
        key === 'model' ||
        data.stats.some((s) => (s as unknown as Record<string, unknown>)[key] != null),
    );
    return fitsTable(data, available);
  }

  if (variant === 'coefficients') {
    const coefs = data.coefficients;
    if (coefs.length === 0) return EMPTY_TABLE;
    const columns = [...(tile.config.columns || ['variable', 'coefficient', 'std_error', 'p_value', 'vif'])];
    const groupsShown = distinctGroupLabels(coefs, data.scope);
    if (groupsShown.length > 1) columns.unshift('group');
    if (modelIdsIn(coefs).length > 1) columns.unshift('model');
    const shown = coefs.slice(0, MAX_TABLE_ROWS);
    return {
      columns,
      rows: shown.map((c) => {
        const row: Record<string, string> = {};
        for (const col of columns) {
          if (col === 'model') row[col] = data.label(c.model_id);
          else if (col === 'group') row[col] = groupLabel(c.group);
          else row[col] = cellText((c as unknown as Record<string, unknown>)[col]);
        }
        return row;
      }),
      note: joinNotes(
        cutNote(shown.length, coefs.length, 'rows'),
        groupsShown.length > 1 ? null : groupsShown[0],
      ),
    };
  }

  if (variant === 'feature_importance') {
    const fit = scopedCoefficients(data);
    const all = featureImportanceRows(fit.rows);
    if (all.length === 0) return EMPTY_TABLE;
    const shown = all.slice(0, 15);
    return {
      columns: ['variable', 'importance'],
      rows: shown.map((d) => ({ variable: d.variable, importance: d.value.toFixed(4) })),
      note: joinNotes(fit.note, cutNote(shown.length, all.length, 'variables')),
    };
  }

  // Default: metrics_summary
  return fitsTable(data, tile.config.columns || ['model', 'test_rmse', 'test_rsq']);
}

function ResultTable({ tile }: { tile: ReportTileType }) {
  const data = useReportData();
  const table = useMemo(() => (data ? resultTable(data, tile) : EMPTY_TABLE), [data, tile]);
  const filteredOut =
    !!data &&
    table.rows.length === 0 &&
    (data.result.modelStats.length > 0 || data.result.outputs.length > 0) &&
    data.stats.length === 0 &&
    data.outputs.length === 0;
  return (
    <TableView
      table={table}
      emptyText={filteredOut ? 'No data available with the current filters' : 'No data available'}
    />
  );
}

function TableContent({ tile }: { tile: ReportTileType }) {
  const variant = tile.config.tableVariant || 'metrics_summary';
  if (variant === 'dataset_overview' || variant === 'column_statistics') {
    return <DatasetTable variant={variant} />;
  }
  return <ResultTable tile={tile} />;
}

function TextContent({ tile }: { tile: ReportTileType }) {
  const { content, textBold, textItalic, textHeading } = tile.config;
  const text = content || 'No content configured.';

  const Tag = textHeading === 'h1' ? 'h1' : textHeading === 'h2' ? 'h2' : textHeading === 'h3' ? 'h3' : 'div';
  const headingClass =
    textHeading === 'h1' ? 'text-xl font-bold' :
    textHeading === 'h2' ? 'text-lg font-semibold' :
    textHeading === 'h3' ? 'text-base font-medium' :
    'text-sm';

  return (
    <Tag
      className={clsx(
        'text-[var(--text-secondary)] leading-relaxed whitespace-pre-wrap',
        headingClass,
        textBold && 'font-bold',
        textItalic && 'italic'
      )}
    >
      {text}
    </Tag>
  );
}

function ModelSummaryContent({ tile }: { tile: ReportTileType }) {
  const data = useReportData();

  const { model, note } = useMemo(() => {
    if (!data) return { model: null as ModelStats | null, note: null as string | null };
    const stats = scopedStats(data);
    const modelId = tile.config.modelId;
    if (modelId) {
      return { model: stats.find((s) => s.model_id === modelId) || null, note: data.scope.groupNote };
    }
    const best = bestByTestRmse(stats);
    return {
      model: best,
      note: joinNotes(
        stats.length > 1 ? `lowest test RMSE of ${stats.length} models` : null,
        data.scope.groupNote,
      ),
    };
  }, [data, tile.config.modelId]);

  if (!data || !model) {
    return (
      <div className="flex items-center justify-center h-full min-h-[80px] text-[var(--text-muted)] text-sm">
        No model data available
      </div>
    );
  }

  const metrics = [
    { label: 'Model', value: data.label(model.model_id) },
    { label: 'Train RMSE', value: model.train_rmse?.toFixed(4) ?? '--' },
    { label: 'Test RMSE', value: model.test_rmse?.toFixed(4) ?? '--' },
    { label: 'Test R-sq', value: model.test_rsq?.toFixed(4) ?? '--' },
    { label: 'Test MAPE', value: model.test_mape?.toFixed(4) ?? '--' },
    { label: 'Test SMAPE', value: model.test_smape?.toFixed(4) ?? '--' },
    { label: 'Train Obs', value: String(model.n_obs_train ?? '--') },
    { label: 'Test Obs', value: String(model.n_obs_test ?? '--') },
    { label: 'Parameters', value: String(model.n_params ?? '--') },
  ];

  return (
    <div>
      <div className="grid grid-cols-3 gap-2">
        {metrics.map(({ label, value }) => (
          <div key={label} className="text-center">
            <div className="text-xs text-[var(--text-muted)] uppercase tracking-wide">
              {label}
            </div>
            <div className="text-sm font-semibold text-[var(--text-primary)] mt-0.5 truncate">
              {value}
            </div>
          </div>
        ))}
      </div>
      <TileNote>{note}</TileNote>
    </div>
  );
}

// ============================================
// Filter Tile Content
// ============================================

interface FilterOption {
  value: string;
  label: string;
  /** Other stored values that mean this option (a model's name for its id). */
  aliases?: string[];
}

const METRIC_FILTER_KEYS = [
  'test_rmse', 'test_mae', 'test_mape', 'test_smape', 'test_rsq', 'test_mda',
  'train_rmse', 'train_mae', 'train_rsq', 'cv_rmse', 'cv_mae', 'cv_rsq',
];

function filterOptionsFor(result: WorkflowResult, filterType: string): FilterOption[] {
  switch (filterType) {
    case 'model': {
      // One option per model: its id is the value, its name the label.
      const label = modelLabeller(result.modelStats);
      const names = new Map<string, string>();
      for (const s of result.modelStats) {
        if (s.model_id && !names.has(s.model_id)) names.set(s.model_id, s.model || s.model_id);
      }
      return [...names.entries()].map(([id, name]) => ({ value: id, label: label(id), aliases: [name] }));
    }
    case 'group': {
      // Real groups only: the "global" label of an ungrouped run is not a group.
      const groups: string[] = [];
      const add = (group: unknown) => {
        if (isUngroupedLabel(group as string | null | undefined)) return;
        const text = String(group);
        if (!groups.includes(text)) groups.push(text);
      };
      for (const g of result.filterOptions?.groups ?? []) add(g);
      for (const s of result.modelStats) add(s.group);
      for (const o of result.outputs) add(o.group);
      return groups.map((g) => ({ value: g, label: g }));
    }
    case 'metric': {
      const first = result.modelStats[0] as unknown as Record<string, unknown> | undefined;
      const keys = first ? METRIC_FILTER_KEYS.filter((k) => first[k] != null) : METRIC_FILTER_KEYS;
      return keys.map((k) => ({ value: k, label: k }));
    }
    case 'split': {
      const splits = new Set<string>();
      for (const o of result.outputs) {
        if (o.split) splits.add(o.split);
      }
      return [...splits].map((s) => ({ value: s, label: s }));
    }
    default:
      return [];
  }
}

function FilterTileContent({ tile, printMode }: { tile: ReportTileType; printMode?: boolean }) {
  const activeResult = useResultsStore((s) => s.getActiveResult());
  const filterType = tile.config.filterType || 'model';
  // A group filter tile and the group selector in the Reports header are one
  // selection, so both use the report's group entry.
  const filterId = filterType === 'group' ? REPORTS_GROUP_FILTER_ID : tile.id;
  const currentFilter = useReportFilterStore((s) => s.filters[filterId]);
  const setFilter = useReportFilterStore((s) => s.setFilter);
  const clearFilter = useReportFilterStore((s) => s.clearFilter);

  const displayAs = tile.config.displayAs || 'dropdown';
  const label = tile.config.label || filterType;

  const options = useMemo(
    () => (activeResult ? filterOptionsFor(activeResult, filterType) : []),
    [activeResult, filterType],
  );

  const stored = currentFilter && currentFilter.filterType === filterType ? currentFilter.selectedValues : undefined;
  const selectedValues = useMemo(() => stored ?? [], [stored]);
  const isSelected = useCallback(
    (option: FilterOption) =>
      selectedValues.includes(option.value) || (option.aliases ?? []).some((a) => selectedValues.includes(a)),
    [selectedValues],
  );

  const handleSelectionChange = useCallback((values: string[]) => {
    if (values.length === 0) {
      clearFilter(filterId);
    } else {
      setFilter(filterId, {
        tileId: filterId,
        filterType,
        selectedValues: values,
      });
    }
  }, [filterId, filterType, setFilter, clearFilter]);

  // A selection made on another run, or for another kind of filter, must not
  // narrow this one: drop what the active result cannot match.
  useEffect(() => {
    if (!activeResult || !currentFilter) return;
    if (currentFilter.filterType !== filterType) {
      if (filterId === tile.id) clearFilter(filterId);
      return;
    }
    const known = (value: string) =>
      options.some((o) => o.value === value || (o.aliases ?? []).includes(value));
    const kept = selectedValues.filter(known);
    if (kept.length !== selectedValues.length) handleSelectionChange(kept);
  }, [activeResult, currentFilter, filterType, filterId, tile.id, options, selectedValues, clearFilter, handleSelectionChange]);

  const toggle = (option: FilterOption, on: boolean) => {
    const others = selectedValues.filter(
      (v) => v !== option.value && !(option.aliases ?? []).includes(v),
    );
    handleSelectionChange(on ? [...others, option.value] : others);
  };

  // Print mode: show selected values as text
  if (printMode) {
    const names = selectedValues.map((v) => options.find((o) => o.value === v)?.label ?? v);
    return (
      <div className="flex flex-col gap-1">
        <div className="text-xs font-medium text-[var(--text-muted)] uppercase tracking-wide">
          {label}
        </div>
        <div className="text-sm text-[var(--text-primary)]">
          {names.length > 0 ? names.join(', ') : 'All'}
        </div>
      </div>
    );
  }

  if (options.length === 0) {
    return (
      <div className="flex items-center justify-center h-full min-h-[60px] text-[var(--text-muted)] text-xs">
        {activeResult && filterType === 'group'
          ? 'This run has no groups.'
          : `No data available for ${filterType} filter`}
      </div>
    );
  }

  // Dropdown display
  if (displayAs === 'dropdown') {
    const single = selectedValues.length === 1 ? options.find(isSelected)?.value ?? '' : '';
    return (
      <div className="flex flex-col gap-1.5">
        <label className="text-xs font-medium text-[var(--text-muted)] uppercase tracking-wide">
          {label}
        </label>
        <select
          aria-label={`Filter by ${label}`}
          className="w-full text-xs rounded-md border px-2 py-1.5
            bg-[var(--bg-tertiary)] text-[var(--text-primary)]
            border-[var(--border-primary)] focus:ring-1 focus:ring-[var(--accent-text)]
            focus:outline-none"
          value={selectedValues.length > 1 ? '__several__' : single}
          onChange={(e) => {
            const val = e.target.value;
            handleSelectionChange(val ? [val] : []);
          }}
        >
          <option value="">All</option>
          {selectedValues.length > 1 && (
            <option value="__several__" disabled>
              {selectedValues.length} selected
            </option>
          )}
          {options.map((opt) => (
            <option key={opt.value} value={opt.value}>{opt.label}</option>
          ))}
        </select>
      </div>
    );
  }

  // Checkbox list display
  if (displayAs === 'checkbox_list') {
    return (
      <div className="flex flex-col gap-1.5">
        <label className="text-xs font-medium text-[var(--text-muted)] uppercase tracking-wide">
          {label}
        </label>
        <div className="max-h-[120px] overflow-auto space-y-0.5">
          {options.map((opt) => (
            <label key={opt.value} className="flex items-center gap-1.5 text-xs text-[var(--text-secondary)] cursor-pointer py-0.5">
              <input
                type="checkbox"
                checked={isSelected(opt)}
                onChange={(e) => toggle(opt, e.target.checked)}
                className="w-3.5 h-3.5 rounded border-[var(--border-primary)] text-[var(--primary)]
                  focus:ring-[var(--accent-text)] bg-[var(--bg-tertiary)]"
              />
              {opt.label}
            </label>
          ))}
        </div>
      </div>
    );
  }

  // Radio display
  return (
    <div className="flex flex-col gap-1.5">
      <label className="text-xs font-medium text-[var(--text-muted)] uppercase tracking-wide">
        {label}
      </label>
      <div className="space-y-0.5">
        <label className="flex items-center gap-1.5 text-xs text-[var(--text-secondary)] cursor-pointer py-0.5">
          <input
            type="radio"
            name={`filter-${tile.id}`}
            checked={selectedValues.length === 0}
            onChange={() => handleSelectionChange([])}
            className="w-3.5 h-3.5 border-[var(--border-primary)] text-[var(--primary)]
              focus:ring-[var(--accent-text)] bg-[var(--bg-tertiary)]"
          />
          All
        </label>
        {options.map((opt) => (
          <label key={opt.value} className="flex items-center gap-1.5 text-xs text-[var(--text-secondary)] cursor-pointer py-0.5">
            <input
              type="radio"
              name={`filter-${tile.id}`}
              checked={selectedValues.length === 1 && isSelected(opt)}
              onChange={() => handleSelectionChange([opt.value])}
              className="w-3.5 h-3.5 border-[var(--border-primary)] text-[var(--primary)]
                focus:ring-[var(--accent-text)] bg-[var(--bg-tertiary)]"
            />
            {opt.label}
          </label>
        ))}
      </div>
    </div>
  );
}

// ============================================
// Slicer Tile Content
// ============================================

function SlicerTileContent({ tile, printMode }: { tile: ReportTileType; printMode?: boolean }) {
  const activeResult = useResultsStore((s) => s.getActiveResult());
  const { filters, setFilter, clearFilter } = useReportFilterStore();
  const currentFilter = filters[tile.id];

  const slicerType = tile.config.slicerType || 'date_range';
  const slicerColumn = tile.config.slicerColumn;
  const label = tile.config.label || (slicerType === 'date_range' ? 'Date Range' : 'Range');

  const { minVal, maxVal } = useMemo(() => {
    if (!activeResult) return { minVal: '', maxVal: '' };

    if (slicerType === 'date_range') {
      const dates = activeResult.outputs
        .map((o) => o.date)
        .filter((d): d is string | Date => d != null)
        .map((d) => outputDay(d))
        .filter((d): d is string => d !== null)
        .sort();

      if (dates.length === 0) return { minVal: '', maxVal: '' };
      return {
        minVal: dates[0],
        maxVal: dates[dates.length - 1],
      };
    }

    // Numeric range
    if (!slicerColumn) return { minVal: '', maxVal: '' };
    const values = activeResult.outputs
      .map((o) => (o as unknown as Record<string, unknown>)[slicerColumn])
      .filter((v): v is number => typeof v === 'number' && !isNaN(v));

    if (values.length === 0) return { minVal: '', maxVal: '' };
    return {
      minVal: String(Math.min(...values)),
      maxVal: String(Math.max(...values)),
    };
  }, [activeResult, slicerType, slicerColumn]);

  const currentMin = currentFilter?.rangeMin != null ? String(currentFilter.rangeMin) : '';
  const currentMax = currentFilter?.rangeMax != null ? String(currentFilter.rangeMax) : '';

  const handleRangeChange = useCallback((newMin: string, newMax: string) => {
    if (!newMin && !newMax) {
      clearFilter(tile.id);
    } else {
      setFilter(tile.id, {
        tileId: tile.id,
        filterType: slicerType,
        column: slicerColumn,
        rangeMin: newMin || undefined,
        rangeMax: newMax || undefined,
      });
    }
  }, [tile.id, slicerType, slicerColumn, setFilter, clearFilter]);

  // Print mode: show range as text
  if (printMode) {
    return (
      <div className="flex flex-col gap-1">
        <div className="text-xs font-medium text-[var(--text-muted)] uppercase tracking-wide">
          {label}
        </div>
        <div className="text-sm text-[var(--text-primary)]">
          {currentMin || minVal} to {currentMax || maxVal}
        </div>
      </div>
    );
  }

  if (!minVal && !maxVal) {
    return (
      <div className="flex items-center justify-center h-full min-h-[60px] text-[var(--text-muted)] text-xs">
        No data available for slicer
      </div>
    );
  }

  if (slicerType === 'date_range') {
    return (
      <div className="flex flex-col gap-1.5">
        <label className="text-xs font-medium text-[var(--text-muted)] uppercase tracking-wide">
          {label}
        </label>
        <div className="flex items-center gap-2">
          <input
            type="date"
            className="flex-1 text-xs rounded-md border px-2 py-1.5
              bg-[var(--bg-tertiary)] text-[var(--text-primary)]
              border-[var(--border-primary)] focus:ring-1 focus:ring-[var(--accent-text)]
              focus:outline-none"
            min={minVal}
            max={maxVal}
            value={currentMin || ''}
            placeholder={minVal}
            onChange={(e) => handleRangeChange(e.target.value, currentMax)}
          />
          <span className="text-xs text-[var(--text-muted)]">to</span>
          <input
            type="date"
            className="flex-1 text-xs rounded-md border px-2 py-1.5
              bg-[var(--bg-tertiary)] text-[var(--text-primary)]
              border-[var(--border-primary)] focus:ring-1 focus:ring-[var(--accent-text)]
              focus:outline-none"
            min={minVal}
            max={maxVal}
            value={currentMax || ''}
            placeholder={maxVal}
            onChange={(e) => handleRangeChange(currentMin, e.target.value)}
          />
        </div>
        <div className="text-xs text-[var(--text-muted)]">
          Range: {minVal} to {maxVal}
        </div>
      </div>
    );
  }

  // Numeric range
  return (
    <div className="flex flex-col gap-1.5">
      <label className="text-xs font-medium text-[var(--text-muted)] uppercase tracking-wide">
        {label}{slicerColumn ? ` (${slicerColumn})` : ''}
      </label>
      <div className="flex items-center gap-2">
        <div className="flex-1">
          <label className="text-xs text-[var(--text-muted)]">Min</label>
          <input
            type="number"
            className="w-full text-xs rounded-md border px-2 py-1.5
              bg-[var(--bg-tertiary)] text-[var(--text-primary)]
              border-[var(--border-primary)] focus:ring-1 focus:ring-[var(--accent-text)]
              focus:outline-none"
            min={minVal}
            max={maxVal}
            value={currentMin}
            placeholder={minVal}
            onChange={(e) => handleRangeChange(e.target.value, currentMax)}
          />
        </div>
        <span className="text-xs text-[var(--text-muted)] mt-3">to</span>
        <div className="flex-1">
          <label className="text-xs text-[var(--text-muted)]">Max</label>
          <input
            type="number"
            className="w-full text-xs rounded-md border px-2 py-1.5
              bg-[var(--bg-tertiary)] text-[var(--text-primary)]
              border-[var(--border-primary)] focus:ring-1 focus:ring-[var(--accent-text)]
              focus:outline-none"
            min={minVal}
            max={maxVal}
            value={currentMax}
            placeholder={maxVal}
            onChange={(e) => handleRangeChange(currentMin, e.target.value)}
          />
        </div>
      </div>
      <div className="text-xs text-[var(--text-muted)]">
        Range: {minVal} to {maxVal}
      </div>
    </div>
  );
}

// ============================================
// Tile type icon mapping
// ============================================

const TILE_TYPE_ICONS: Record<string, typeof BarChart3> = {
  metric_card: Activity,
  chart: BarChart3,
  table: Table2,
  text: FileText,
  model_summary: TrendingUp,
  filter: Filter,
  slicer: SlidersHorizontal,
  scenario: TrendingUp,
};

// ============================================
// Main ReportTile Component
// ============================================

interface ReportTileProps {
  tile: ReportTileType;
  onRemove: (id: string) => void;
  onResize: (id: string, size: TileSize) => void;
  onEdit: (tile: ReportTileType) => void;
  /** H-P1-69: button path for reorder (HTML5 drag is unreliable on iPadOS). */
  onMove?: (id: string, direction: 'earlier' | 'later') => void;
  canMoveEarlier?: boolean;
  canMoveLater?: boolean;
  isDragging?: boolean;
  printMode?: boolean;
  dragHandleProps?: {
    onDragStart: (e: React.DragEvent) => void;
    draggable: true;
  };
}

export function ReportTile({
  tile,
  onRemove,
  onResize,
  onEdit,
  onMove,
  canMoveEarlier = true,
  canMoveLater = true,
  isDragging = false,
  printMode = false,
  dragHandleProps,
}: ReportTileProps) {
  const Icon = TILE_TYPE_ICONS[tile.type] || BarChart3;
  const isSmall = tile.size === 'small';

  const nextSize: TileSize =
    tile.size === 'small' ? 'medium' : tile.size === 'medium' ? 'large' : tile.size === 'large' ? 'full' : 'small';

  const renderContent = () => {
    switch (tile.type) {
      case 'metric_card':
        return <MetricCardContent tile={tile} />;
      case 'chart':
        return <ChartContent tile={tile} />;
      case 'table':
        return <TableContent tile={tile} />;
      case 'text':
        return <TextContent tile={tile} />;
      case 'model_summary':
        return <ModelSummaryContent tile={tile} />;
      case 'filter':
        return <FilterTileContent tile={tile} printMode={printMode} />;
      case 'slicer':
        return <SlicerTileContent tile={tile} printMode={printMode} />;
      case 'scenario':
        return <ScenarioTileContent tile={tile} />;
      default:
        return <div className="text-[var(--text-muted)] text-sm">Unknown tile type</div>;
    }
  };

  return (
    <motion.div
      layout
      // The HTML export reads each tile from the page by these two attributes.
      data-report-tile={tile.id}
      initial={{ opacity: 0, scale: 0.95 }}
      animate={{ opacity: 1, scale: 1 }}
      exit={{ opacity: 0, scale: 0.95 }}
      transition={{ duration: 0.2 }}
      className={clsx(
        'rounded-lg border bg-[var(--bg-secondary)]',
        'overflow-hidden flex flex-col',
        printMode ? 'shadow-none break-inside-avoid' : 'shadow-[var(--shadow-md)]',
        isDragging
          ? 'border-[var(--accent-text)] opacity-50'
          : 'border-[var(--border-primary)]',
        // Grid span classes
        (tile.size === 'large' || tile.size === 'full') && 'col-span-1 sm:col-span-2 lg:col-span-3',
        tile.size === 'medium' && 'col-span-1 sm:col-span-2',
        tile.size === 'small' && 'col-span-1'
      )}
    >
      {/* Header */}
      <div
        className={clsx(
          'flex flex-wrap items-center justify-between gap-y-1 px-3 py-2',
          'bg-[var(--header-bg)] text-[var(--header-text)]',
          'border-b border-[var(--border-primary)]'
        )}
      >
        <div className="flex items-center gap-2 min-w-0">
          {!printMode && (
            <span
              className="shell-hit inline-flex items-center justify-center cursor-grab active:cursor-grabbing text-[var(--header-text)] opacity-50 hover:opacity-100 flex-shrink-0"
              title="Drag to reorder"
              {...dragHandleProps}
            >
              <GripVertical className="w-4 h-4" />
            </span>
          )}
          <Icon className="w-3.5 h-3.5 flex-shrink-0 opacity-70" />
          <span className="text-xs font-semibold truncate">{tile.title}</span>
        </div>
        {!printMode && (
          <div className="flex items-center gap-1 flex-shrink-0">
            {/* Edit button */}
            <button
              onClick={() => onEdit(tile)}
              className="shell-hit inline-flex items-center justify-center p-1 rounded hover:bg-white/10 transition-colors"
              title="Edit tile"
              aria-label="Edit tile"
            >
              <Settings2 className="w-3 h-3" />
            </button>
            {/* Resize toggle */}
            <button
              onClick={() => onResize(tile.id, nextSize)}
              className="shell-hit inline-flex items-center justify-center p-1 rounded hover:bg-white/10 transition-colors"
              title={`Resize to ${nextSize}`}
              aria-label={`Resize to ${nextSize}`}
            >
              {isSmall ? (
                <Maximize2 className="w-3 h-3" />
              ) : (
                <Minimize2 className="w-3 h-3" />
              )}
            </button>
            {/* H-P1-69: move earlier / later */}
            {onMove && (
              <>
                <button
                  onClick={() => onMove(tile.id, 'earlier')}
                  disabled={!canMoveEarlier}
                  className="shell-hit inline-flex items-center justify-center p-1 rounded hover:bg-white/10 transition-colors disabled:opacity-30"
                  title="Move earlier"
                  aria-label="Move tile earlier"
                >
                  <ChevronLeft className="w-3 h-3" />
                </button>
                <button
                  onClick={() => onMove(tile.id, 'later')}
                  disabled={!canMoveLater}
                  className="shell-hit inline-flex items-center justify-center p-1 rounded hover:bg-white/10 transition-colors disabled:opacity-30"
                  title="Move later"
                  aria-label="Move tile later"
                >
                  <ChevronRight className="w-3 h-3" />
                </button>
              </>
            )}
            {/* Remove button: set apart from the neighbouring targets; TileGrid
                shows an Undo toast instead of a confirm. */}
            <button
              onClick={() => onRemove(tile.id)}
              className="shell-hit ml-2 inline-flex items-center justify-center p-1 rounded hover:bg-[color-mix(in_srgb,var(--destructive)_20%,transparent)] text-[var(--destructive-text)] transition-colors"
              title="Remove tile"
              aria-label="Remove tile"
            >
              <X className="w-3 h-3" />
            </button>
          </div>
        )}
      </div>

      {/* Content */}
      <div className="p-3 flex-1" data-report-tile-content>{renderContent()}</div>
    </motion.div>
  );
}
