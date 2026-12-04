/**
 * BacktestTab - Vintage backtesting configuration and results visualization
 *
 * Allows users to run VintageCV backtesting against fitted models and view
 * 4 plot types: accuracy over time, horizon comparison, vintage drift, revision impact.
 */

import { useState, useCallback, useEffect, useMemo, useRef } from 'react';
import { SafePlot as Plot } from '../../components/charts/SafePlot';
import {
  Clock,
  History,
  Play,
  Loader2,
  AlertCircle,
  BarChart3,
  TrendingUp,
  GitCompare,
  Layers,
} from 'lucide-react';
import { Card, CardContent, CardHeader } from '../../components/ui/Card';
import { NoRunEmptyState } from '../../components/common/NoRunEmptyState';
import { Button } from '../../components/ui/Button';
import { Select } from '../../components/ui/Select';
import { Input } from '../../components/ui/Input';
import { useChartTheme } from '../../hooks/useChartTheme';
import { useResultsStore } from '../../store/resultsStore';
import { useWorkflowStore } from '../../store/workflowStore';
import { asOfBody } from '../../services/asOf';
import {
  runBacktest,
  getBacktestResults,
  getBacktestVisualization,
  listBacktests,
} from '../../api/backtest';
import type { BacktestConfig } from '../../types/modelResults';
import type {
  BacktestMetrics,
  BacktestVisualization,
  BacktestRunRequest,
  VintageCVConfig,
} from '../../types';
import { buildBacktestFigure, type BacktestPlotType } from './backtestPlots';
import { DriftPanel } from './DriftPanel';
import {
  backtestBlocker,
  backtestModelOptions,
  columnOptions,
  headingForModel,
  initialVintageColumn,
  lastFinishedBacktest,
  storedBacktestTime,
  summaryMetricRows,
  type CvTone,
} from './backtestSetup';

/** Text colour of a coefficient of variation, from the theme tokens. */
const CV_TONE_CLASS: Record<CvTone, string> = {
  stable: 'text-[var(--accent-text)]',
  moderate: 'text-[var(--warning-text)]',
  unstable: 'text-[var(--destructive-text)]',
};
const CV_TONE_WORD: Record<CvTone, string> = {
  stable: 'stable',
  moderate: 'moderate',
  unstable: 'unstable',
};

type PlotType = BacktestPlotType;

const PLOT_TYPES: { value: PlotType; label: string; icon: React.ReactNode }[] = [
  { value: 'accuracy_over_time', label: 'Accuracy Over Time', icon: <TrendingUp className="w-4 h-4" /> },
  { value: 'horizon_comparison', label: 'Horizon Comparison', icon: <BarChart3 className="w-4 h-4" /> },
  { value: 'vintage_drift', label: 'Vintage Drift', icon: <GitCompare className="w-4 h-4" /> },
  { value: 'revision_impact', label: 'Revision Impact', icon: <Layers className="w-4 h-4" /> },
];

const METRIC_OPTIONS = [
  { value: 'rmse', label: 'RMSE' },
  { value: 'mae', label: 'MAE' },
  { value: 'mape', label: 'MAPE' },
  { value: 'smape', label: 'SMAPE' },
];

const EMPTY_PLOTS: Record<PlotType, BacktestVisualization | null> = {
  accuracy_over_time: null,
  horizon_comparison: null,
  vintage_drift: null,
  revision_impact: null,
};

type FuturePredictors = NonNullable<VintageCVConfig['future_predictors']>;

const FUTURE_PREDICTOR_OPTIONS: { value: FuturePredictors; label: string; help: string }[] = [
  {
    value: 'persistence',
    label: 'Last known value',
    help:
      'A test predictor with no revision published by the forecast date takes its last value in the fold\'s training rows. Point-in-time.',
  },
  {
    value: 'first_release',
    label: 'First release (not point-in-time)',
    help:
      'A test predictor with no revision published by the forecast date takes its first release, which came out after the forecast date. Scores can look better than a live forecast would.',
  },
  {
    value: 'unavailable',
    label: 'Leave blank (strict)',
    help:
      'A test predictor with no revision published by the forecast date is left blank. Strictly point-in-time, but most models cannot predict from blank inputs.',
  },
];

export function BacktestTab() {
  const { baseLayout, groupColors } = useChartTheme();
  const { getActiveResult } = useResultsStore();
  const activeResult = getActiveResult();
  // The vintage dataset to run VintageCV against is the originally-uploaded
  // file (a workflow job id is NOT an uploaded dataset). UX-2.
  const dataFileId = useWorkflowStore((s) => s.dataConfig.selectedFileId);
  const asOf = useWorkflowStore((s) => s.dataConfig.asOf);
  const dateColumn = useWorkflowStore((s) => s.dataConfig.dateColumn);
  const groupColumn = useWorkflowStore((s) => s.dataConfig.groupColumn);

  // Configuration state
  const [config, setConfig] = useState<BacktestConfig>({
    n_vintages: 5,
    horizon: 12,
    gap: 0,
    metric: 'rmse',
  });
  const availableColumns = useWorkflowStore((s) => s.getAvailableColumns());
  // Ultrareview FEAT-BACKTEST: do not hardcode vintage/date columns. They start
  // from the Data tab's as-of vintage column and date column. With no as-of
  // column the vintage field starts empty: the observation date is not one.
  const [vintageCol, setVintageCol] = useState(() => initialVintageColumn(asOf?.vintageColumn));
  const [dateCol, setDateCol] = useState(() => dateColumn || '');
  const columnChoices = useMemo(() => columnOptions(availableColumns), [availableColumns]);
  const canChooseColumn = columnChoices.length > 0;
  // A vintage backtest cannot run without an as-of column of its own.
  const blocker = backtestBlocker({ vintageCol, dateCol, canChooseColumn });
  const [futurePredictors, setFuturePredictors] = useState<FuturePredictors>('persistence');
  // The run's workflows. A backtest refits one of them; the first is the default.
  const modelOptions = useMemo(
    () => backtestModelOptions(activeResult?.stats),
    [activeResult?.stats],
  );
  const [chosenModel, setChosenModel] = useState('');
  const selectedModel = modelOptions.some((o) => o.value === chosenModel)
    ? chosenModel
    : (modelOptions[0]?.value ?? '');

  // Execution state
  const [isRunning, setIsRunning] = useState(false);
  const [backtestId, setBacktestId] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  // When true the "error" string is an informational notice, not a failure
  const [isNotAvailable, setIsNotAvailable] = useState(false);

  // Results state
  const [metrics, setMetrics] = useState<BacktestMetrics | null>(null);
  const [activePlot, setActivePlot] = useState<PlotType>('accuracy_over_time');
  const [plotData, setPlotData] =
    useState<Record<PlotType, BacktestVisualization | null>>(EMPTY_PLOTS);
  const [plotLoading, setPlotLoading] = useState(false);
  // Plot types whose last fetch failed; Retry clears the entry.
  const [plotFailed, setPlotFailed] = useState<Partial<Record<PlotType, boolean>>>({});
  // When the results on screen are a stored backtest reloaded on opening the
  // tab: when it finished. Null for a backtest run in this visit.
  const [restoredAt, setRestoredAt] = useState<string | null>(null);
  // True once the user starts a run, so a slower reload cannot replace it.
  const runStarted = useRef(false);

  const jobId = activeResult?.jobId;

  // Opening the tab reloads the last backtest stored for this run, so a
  // finished backtest is still there after a visit to another tab or a reload.
  useEffect(() => {
    if (!jobId) return;
    let cancelled = false;
    runStarted.current = false;
    (async () => {
      try {
        const last = lastFinishedBacktest(await listBacktests(jobId));
        if (!last || cancelled || runStarted.current) return;
        const stored = await getBacktestResults(last.backtest_id);
        if (cancelled || runStarted.current) return;
        setPlotData(EMPTY_PLOTS);
        setPlotFailed({});
        setBacktestId(last.backtest_id);
        setMetrics({ ...stored, wflow_id: stored.wflow_id ?? last.wflow_id });
        setRestoredAt(storedBacktestTime(last.completed_at ?? last.created_at));
      } catch {
        // Nothing stored that can be read: the tab opens on its empty state.
      }
    })();
    return () => {
      cancelled = true;
    };
  }, [jobId]);

  const handleRunBacktest = useCallback(async () => {
    if (!jobId || blocker) return;

    runStarted.current = true;
    setRestoredAt(null);
    setPlotFailed({});
    setIsRunning(true);
    setError(null);
    setIsNotAvailable(false);
    setMetrics(null);
    setBacktestId(null);
    setPlotData(EMPTY_PLOTS);

    try {
      // UX-2: run the backtest against the *fitted* workflow (workflow_id = jobId)
      // and supply the originally-uploaded vintage dataset as data_file_id. The
      // previous payload sent data_file_id=jobId (not a real dataset) and stuffed
      // vintage settings (n_vintages/horizon/gap/metric) into workflow_config —
      // which the backend interprets as model config — so it always fell through
      // to "not available". Vintage settings now live under vintage_cv.
      const snapshot = asOfBody(asOf, dateColumn, groupColumn);
      const request: BacktestRunRequest = {
        // data_file_id is required by the backend (VintageCV reads it). Use the
        // uploaded file; only fall back to the job id if no upload is selected.
        data_file_id: dataFileId || jobId,
        workflow_id: jobId,
        ...(selectedModel ? { wflow_id: selectedModel } : {}),
        vintage_cv: {
          vintage_col: vintageCol,
          date_col: dateCol,
          initial: `${config.horizon} months`,
          assess: `${config.horizon} months`,
          skip: `${config.gap} months`,
          vintage_selection: 'latest' as const,
          slice_limit: config.n_vintages,
          future_predictors: futurePredictors,
        },
        ...(snapshot ? { as_of: snapshot.as_of } : {}),
      };
      const result = await runBacktest(request);

      // Handle not_available status gracefully — this occurs when the workflow
      // run did not include a dedicated vintage dataset.
      if (result.status === 'not_available') {
        setIsNotAvailable(true);
        setError(
          result.error ||
          'Backtest not enabled for this run. To use vintage backtesting, ' +
          'upload a dataset that contains a vintage (as-of-date) column and ' +
          'run a dedicated backtest workflow.'
        );
        return;
      }

      // The run itself failed (for example every fold failed): say why
      // straight away rather than polling for results that do not exist.
      if (result.status === 'failed') {
        setError(result.error ? `Backtest failed: ${result.error}` : 'Backtest failed.');
        return;
      }

      if (result.backtest_id) {
        setBacktestId(result.backtest_id);

        // Poll for results
        let attempts = 0;
        const maxAttempts = 30;
        while (attempts < maxAttempts) {
          await new Promise((resolve) => setTimeout(resolve, 2000));
          try {
            const metricsResult = await getBacktestResults(result.backtest_id);
            if (metricsResult) {
              setMetrics({
                ...metricsResult,
                wflow_id: metricsResult.wflow_id ?? result.wflow_id ?? (selectedModel || null),
              });
              break;
            }
          } catch (err) {
            const message = err instanceof Error ? err.message : String(err);
            if (!/still running/i.test(message)) {
              setError(message);
              break;
            }
          }
          attempts++;
        }

        if (attempts >= maxAttempts) {
          setError('Backtest timed out. Check results later.');
        }
      }
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Failed to run backtest');
    } finally {
      setIsRunning(false);
    }
  }, [jobId, blocker, config, dataFileId, vintageCol, dateCol, futurePredictors, asOf, dateColumn, groupColumn, selectedModel]);

  // The selected plot is loaded as soon as there are results to plot: on a
  // finished run, on a reloaded backtest, and when another plot type is
  // chosen. A failed load is kept as failed until the user retries.
  const hasResults = metrics !== null;
  const activePlotLoaded = plotData[activePlot] !== null;
  const activePlotFailed = plotFailed[activePlot] === true;
  useEffect(() => {
    if (!backtestId || !hasResults || activePlotLoaded || activePlotFailed) return;
    let cancelled = false;
    setPlotLoading(true);
    getBacktestVisualization(backtestId, activePlot)
      .then((viz) => {
        if (!cancelled) setPlotData((prev) => ({ ...prev, [activePlot]: viz }));
      })
      .catch(() => {
        if (!cancelled) setPlotFailed((prev) => ({ ...prev, [activePlot]: true }));
      })
      .finally(() => {
        if (!cancelled) setPlotLoading(false);
      });
    return () => {
      cancelled = true;
      setPlotLoading(false);
    };
  }, [backtestId, hasResults, activePlot, activePlotLoaded, activePlotFailed]);

  const retryActivePlot = useCallback(() => {
    setPlotFailed((prev) => ({ ...prev, [activePlot]: false }));
  }, [activePlot]);

  if (!activeResult) {
    return (
      <NoRunEmptyState
        shows="This tab re-scores the run's models over past data vintages and checks for drift."
        icon={History}
      />
    );
  }

  const backtestedModel = metrics?.wflow_id ?? null;
  const currentPlotViz = plotData[activePlot];
  const currentFigure = currentPlotViz
    ? buildBacktestFigure(activePlot, currentPlotViz.data, {
        metric: config.metric,
        colors: groupColors,
      })
    : null;

  return (
    <div className="space-y-6">
      {/* Header */}
      <div className="flex items-center justify-between">
        <div className="flex items-center gap-3">
          <Clock className="w-6 h-6 text-emerald-400" />
          <div>
            <h2 className="text-lg font-semibold text-[var(--text-primary)]">
              Vintage Backtesting
            </h2>
            <p className="text-sm text-[var(--text-muted)]">
              Evaluate model stability across data vintages
            </p>
          </div>
        </div>
        <Button
          variant="primary"
          onClick={handleRunBacktest}
          disabled={isRunning || !jobId || blocker !== null}
          aria-describedby={blocker ? 'backtest-blocker' : undefined}
        >
          {isRunning ? (
            <>
              <Loader2 className="w-4 h-4 mr-2 animate-spin" />
              Running...
            </>
          ) : (
            <>
              <Play className="w-4 h-4 mr-2" />
              Run Backtest
            </>
          )}
        </Button>
      </div>

      {blocker && (
        <div
          id="backtest-blocker"
          role="status"
          className="flex items-start gap-2 px-4 py-3 rounded-lg border border-[var(--border-primary)] bg-[var(--bg-secondary)]"
        >
          <AlertCircle className="w-4 h-4 mt-0.5 shrink-0 text-[var(--warning)]" aria-hidden="true" />
          <span className="text-sm text-[var(--text-primary)]">{blocker}</span>
        </div>
      )}

      <div className="grid grid-cols-1 lg:grid-cols-4 gap-6">
        {/* Configuration Panel */}
        <Card>
          <CardHeader>
            <span className="font-medium text-[var(--text-primary)]">Configuration</span>
          </CardHeader>
          <CardContent className="space-y-4">
            {modelOptions.length > 0 && (
              <div>
                <label htmlFor="backtest-model" className="text-xs text-[var(--text-muted)] block mb-1">
                  Model
                </label>
                <Select
                  id="backtest-model"
                  aria-label="Model"
                  value={selectedModel}
                  onChange={setChosenModel}
                  options={modelOptions}
                />
                <p className="mt-1 text-xs text-[var(--text-muted)]">
                  A backtest refits one model of the run on each vintage.
                </p>
              </div>
            )}
            <div>
              <label htmlFor="backtest-vintage-column" className="text-xs text-[var(--text-muted)] block mb-1">
                Vintage column (as-of)
              </label>
              {canChooseColumn ? (
                <Select
                  id="backtest-vintage-column"
                  aria-label="Vintage column (as-of)"
                  value={vintageCol}
                  onChange={setVintageCol}
                  placeholder="Choose the as-of column"
                  options={columnChoices}
                />
              ) : (
                <Input
                  id="backtest-vintage-column"
                  type="text"
                  aria-label="Vintage column (as-of)"
                  value={vintageCol}
                  onChange={(e) => setVintageCol(e.target.value)}
                  placeholder="e.g. as_of_date"
                />
              )}
            </div>
            <div>
              <label htmlFor="backtest-date-column" className="text-xs text-[var(--text-muted)] block mb-1">
                Observation date column
              </label>
              {canChooseColumn ? (
                <Select
                  id="backtest-date-column"
                  aria-label="Observation date column"
                  value={dateCol}
                  onChange={setDateCol}
                  placeholder="Choose the date column"
                  options={columnChoices}
                />
              ) : (
                <Input
                  id="backtest-date-column"
                  type="text"
                  aria-label="Observation date column"
                  value={dateCol}
                  onChange={(e) => setDateCol(e.target.value)}
                  placeholder="e.g. date"
                />
              )}
            </div>
            <div>
              <label htmlFor="backtest-n-vintages" className="text-xs text-[var(--text-muted)] block mb-1">
                N Vintages (1-20)
              </label>
              <Input
                id="backtest-n-vintages"
                type="number"
                value={config.n_vintages}
                onChange={(e) =>
                  setConfig((prev) => ({
                    ...prev,
                    n_vintages: Math.max(1, Math.min(20, parseInt(e.target.value, 10) || 1)),
                  }))
                }
                min={1}
                max={20}
              />
            </div>

            <div>
              <label htmlFor="backtest-horizon" className="text-xs text-[var(--text-muted)] block mb-1">
                Horizon (1-52)
              </label>
              <Input
                id="backtest-horizon"
                type="number"
                value={config.horizon}
                onChange={(e) =>
                  setConfig((prev) => ({
                    ...prev,
                    horizon: Math.max(1, Math.min(52, parseInt(e.target.value, 10) || 1)),
                  }))
                }
                min={1}
                max={52}
              />
            </div>

            <div>
              <label htmlFor="backtest-gap" className="text-xs text-[var(--text-muted)] block mb-1">
                Gap (0-12)
              </label>
              <Input
                id="backtest-gap"
                type="number"
                value={config.gap}
                onChange={(e) =>
                  setConfig((prev) => ({
                    ...prev,
                    gap: Math.max(0, Math.min(12, parseInt(e.target.value, 10) || 0)),
                  }))
                }
                min={0}
                max={12}
              />
            </div>

            <div>
              <label htmlFor="backtest-future-predictors" className="text-xs text-[var(--text-muted)] block mb-1">
                Future predictors
              </label>
              <Select
                id="backtest-future-predictors"
                aria-label="Future predictors"
                value={futurePredictors}
                onChange={(v) => setFuturePredictors(v as FuturePredictors)}
                options={FUTURE_PREDICTOR_OPTIONS.map((o) => ({ value: o.value, label: o.label }))}
              />
              <p className="mt-1 text-xs text-[var(--text-muted)]">
                {FUTURE_PREDICTOR_OPTIONS.find((o) => o.value === futurePredictors)?.help}
              </p>
            </div>

            <div>
              <label htmlFor="backtest-metric" className="text-xs text-[var(--text-muted)] block mb-1">
                Metric
              </label>
              <Select
                id="backtest-metric"
                aria-label="Metric"
                value={config.metric}
                onChange={(v) => setConfig((prev) => ({ ...prev, metric: v }))}
                options={METRIC_OPTIONS}
              />
            </div>
          </CardContent>
        </Card>

        {/* Results Panel */}
        <div className="lg:col-span-3 space-y-4">
          {error && isNotAvailable && (
            <Card>
              <CardContent className="py-10">
                <div className="flex flex-col items-center justify-center text-center">
                  <Clock className="w-10 h-10 text-amber-400 mb-4" />
                  <h3 className="text-base font-semibold text-[var(--text-primary)] mb-2">
                    Backtest Not Available for This Run
                  </h3>
                  <p className="text-sm text-[var(--text-muted)] max-w-md">
                    {error}
                  </p>
                </div>
              </CardContent>
            </Card>
          )}

          {error && !isNotAvailable && (
            <div className="flex items-center gap-2 px-4 py-3 rounded-lg bg-red-500/10 border border-red-500/30">
              <AlertCircle className="w-4 h-4 text-red-400 shrink-0" />
              <span className="text-sm text-red-400">{error}</span>
            </div>
          )}

          {isRunning && (
            <Card>
              <CardContent className="py-12">
                <div className="flex flex-col items-center justify-center text-center">
                  <Loader2 className="w-8 h-8 text-emerald-400 animate-spin mb-4" />
                  <p className="text-sm text-[var(--text-muted)]">
                    Running vintage backtesting with {config.n_vintages} vintages...
                  </p>
                </div>
              </CardContent>
            </Card>
          )}

          {!isRunning && !metrics && !error && (
            <Card>
              <CardContent className="py-12">
                <div className="flex flex-col items-center justify-center text-center">
                  <Clock className="w-8 h-8 text-[var(--text-muted)] mb-4" />
                  <p className="text-sm text-[var(--text-muted)]">
                    Configure parameters and click "Run Backtest" to evaluate model stability
                    across data vintages.
                  </p>
                </div>
              </CardContent>
            </Card>
          )}

          {metrics && (
            <>
              {/* Drift summary: recent vintages against the earlier ones */}
              {restoredAt && (
                <p className="text-sm text-[var(--text-muted)]" data-testid="backtest-restored">
                  Showing the last backtest stored for this run
                  {backtestedModel ? ` (${backtestedModel})` : ''}, finished {restoredAt}. Run
                  Backtest replaces it.
                </p>
              )}
              {backtestId && (
                <DriftPanel key={backtestId} backtestId={backtestId} wflowId={backtestedModel} />
              )}

              {/* Plot Type Selector */}
              <div className="flex items-center gap-2 flex-wrap">
                {PLOT_TYPES.map((pt) => (
                  <Button
                    key={pt.value}
                    variant={activePlot === pt.value ? 'primary' : 'ghost'}
                    size="sm"
                    aria-pressed={activePlot === pt.value}
                    onClick={() => setActivePlot(pt.value)}
                  >
                    {pt.icon}
                    <span className="ml-1.5">{pt.label}</span>
                  </Button>
                ))}
              </div>

              {/* Chart */}
              <Card>
                <CardContent className="p-0">
                  {plotLoading ? (
                    <div className="flex items-center justify-center h-[400px]">
                      <Loader2 className="w-6 h-6 text-emerald-400 animate-spin" />
                    </div>
                  ) : currentFigure && currentFigure.emptyMessage ? (
                    <div
                      className="flex items-center justify-center h-[400px] px-6 text-[var(--text-muted)]"
                      data-testid="backtest-plot-empty"
                    >
                      <div className="text-center max-w-md">
                        <BarChart3 className="w-8 h-8 mx-auto mb-2 opacity-40" />
                        <p className="text-sm">{currentFigure.emptyMessage}</p>
                      </div>
                    </div>
                  ) : currentFigure ? (
                    <div data-testid="backtest-plot" data-plot-type={activePlot}>
                      {/* The title is a line above the figure: inside it, the
                          modebar (top right) covers a centred title on a phone. */}
                      <p className="px-4 pt-3 text-sm font-medium text-[var(--text-primary)]">
                        {headingForModel(
                          PLOT_TYPES.find((p) => p.value === activePlot)?.label || '',
                          backtestedModel,
                        )}
                      </p>
                      {currentFigure.note && (
                        <p className="px-4 pt-1 text-xs text-[var(--text-muted)]">{currentFigure.note}</p>
                      )}
                      <Plot
                        data={currentFigure.traces}
                        layout={{
                          ...baseLayout,
                          ...currentFigure.layout,
                          xaxis: { ...baseLayout.xaxis, ...currentFigure.layout.xaxis },
                          yaxis: { ...baseLayout.yaxis, ...currentFigure.layout.yaxis },
                          legend: { ...baseLayout.legend, ...currentFigure.layout.legend },
                          ...(currentFigure.layout.yaxis2
                            ? { yaxis2: { ...baseLayout.yaxis, ...currentFigure.layout.yaxis2 } }
                            : {}),
                          margin: { t: 36, b: 50, l: 60, r: 40 },
                          hovermode: 'closest' as const,
                        }}
                        config={{ responsive: true, displayModeBar: true }}
                        style={{ width: '100%', height: '400px' }}
                      />
                    </div>
                  ) : activePlotFailed ? (
                    <div
                      role="alert"
                      className="flex items-center justify-center h-[400px] px-6 text-[var(--text-muted)]"
                      data-testid="backtest-plot-error"
                    >
                      <div className="text-center max-w-md">
                        <AlertCircle className="w-8 h-8 mx-auto mb-2 text-[var(--warning)]" />
                        <p className="text-sm text-[var(--text-primary)]">
                          This chart could not be loaded. The backtest itself is stored; try
                          loading the chart again.
                        </p>
                        <Button variant="secondary" size="sm" className="mt-3" onClick={retryActivePlot}>
                          Retry
                        </Button>
                      </div>
                    </div>
                  ) : (
                    <div className="flex items-center justify-center h-[400px] text-[var(--text-muted)]">
                      <div className="text-center">
                        <BarChart3 className="w-8 h-8 mx-auto mb-2 opacity-40" />
                        <p className="text-sm">
                          {backtestId ? 'Loading the chart...' : 'No plot data available'}
                        </p>
                      </div>
                    </div>
                  )}
                </CardContent>
              </Card>

              {/* Summary Metrics Table */}
              {metrics.average_metrics && Object.keys(metrics.average_metrics).length > 0 && (
                <Card>
                  <CardHeader>
                    <span className="font-medium text-[var(--text-primary)] break-words min-w-0">
                      {headingForModel('Summary Metrics', backtestedModel)}
                    </span>
                  </CardHeader>
                  <CardContent>
                    <div className="overflow-x-auto">
                      <table className="w-full text-sm">
                        <thead>
                          <tr className="border-b border-[var(--border-primary)]">
                            <th className="text-left py-2 px-3 text-[var(--text-muted)] font-medium">
                              Metric
                            </th>
                            <th className="text-right py-2 px-3 text-[var(--text-muted)] font-medium">
                              Average
                            </th>
                            <th className="text-right py-2 px-3 text-[var(--text-muted)] font-medium">
                              Std across folds
                            </th>
                            <th
                              className="text-right py-2 px-3 text-[var(--text-muted)] font-medium"
                              title="Standard deviation across folds divided by the absolute fold mean. Up to 0.15 is stable, above 0.30 unstable. Not shown for R² or when the mean is near zero."
                            >
                              CV (std / |mean|)
                            </th>
                          </tr>
                        </thead>
                        <tbody>
                          {summaryMetricRows(metrics).map((row) => (
                            <tr
                              key={row.metric}
                              className="border-b border-[var(--border-primary)] last:border-0"
                            >
                              <td className="py-2 px-3 text-[var(--text-primary)] text-xs">
                                {row.label}
                              </td>
                              <td className="py-2 px-3 text-right text-[var(--text-primary)] font-mono">
                                {row.average !== null ? row.average.toFixed(4) : '-'}
                              </td>
                              <td className="py-2 px-3 text-right text-[var(--text-primary)] font-mono">
                                {row.std !== null ? row.std.toFixed(4) : '-'}
                              </td>
                              <td className="py-2 px-3 text-right font-mono">
                                {row.cv !== null && row.tone ? (
                                  <span
                                    className={CV_TONE_CLASS[row.tone]}
                                    title={`Spread across folds: ${CV_TONE_WORD[row.tone]}`}
                                  >
                                    {row.cv.toFixed(2)}
                                  </span>
                                ) : (
                                  <span className="text-[var(--text-muted)]">-</span>
                                )}
                              </td>
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </div>
                  </CardContent>
                </Card>
              )}
            </>
          )}
        </div>
      </div>
    </div>
  );
}
