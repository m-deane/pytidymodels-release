/**
 * ForecastPanel - Generate and visualize h-step ahead forecasts
 *
 * Provides controls for horizon/frequency selection and displays
 * historical + forecast data with optional confidence bands.
 */

import { useState, useEffect, useCallback, useRef } from 'react';
import { TrendingUp, Loader2, AlertCircle, RefreshCw, Download, Copy } from 'lucide-react';
import { Card } from '../ui/Card';
import { SafePlot } from '../charts/SafePlot';
import { usePlotlyThemeLayout, getPlotlySemanticColors } from '../charts/plotlyTheme';
import {
  generateForecast,
  getForecastFrequencies,
  getForecastInputs,
  previewHorizon,
} from '../../api/forecast';
import { horizonFields } from '../../api/forecastHorizon';
import type { ForecastFrequency, ForecastInputs } from '../../types';
import { parseCsvToRecords } from '../../utils/parseCsvToRecords';
import { downloadCSV } from '../../utils/csvExport';
import { formatNumber } from '../../utils/numberFormat';
import {
  DEFAULT_FORECAST_SESSION,
  useScenarioSessionStore,
  type ForecastSession,
} from '../../store/scenarioSessionStore';
import {
  coverageLabel,
  forecastCsv,
  forecastOverlapNote,
  forecastTableRows,
  frequencyLabel,
  futureInputsSentence,
  hasInterval,
  heldScenarioNote,
  historyLeadsIntoForecast,
  holdLastBlockedReason,
  holdLastRows,
  isMissingPredictorsError,
  recordedThrough,
  templateCsv,
} from './forecastPanelHelpers';

interface ForecastPanelProps {
  workflowId: string;
  modelId?: string;
  group?: string;
}

export default function ForecastPanel({ workflowId, modelId, group }: ForecastPanelProps) {
  // Settings, files and the last forecast live in the session store, keyed by
  // run, so they are still here after a visit to another tab.
  const session =
    useScenarioSessionStore((s) => s.forecast[workflowId]) ?? DEFAULT_FORECAST_SESSION;
  const patchForecast = useScenarioSessionStore((s) => s.patchForecast);
  const patch = useCallback(
    (change: Partial<ForecastSession>) => patchForecast(workflowId, change),
    [patchForecast, workflowId],
  );
  const {
    horizon,
    frequency,
    result,
    error,
    newDataRows,
    newDataFileName,
    coverage,
    confMethod,
    keepData,
    arrangeIndex,
    actualRows,
    actualFileName,
    holdLast,
    resultHeldLast,
  } = session;
  const [frequencies, setFrequencies] = useState<ForecastFrequency[]>([]);
  const [loading, setLoading] = useState(false);
  const [newDataParseError, setNewDataParseError] = useState<string | null>(null);
  const [stepPreview, setStepPreview] = useState<number | null>(null);
  const [previewError, setPreviewError] = useState<string | null>(null);
  const previewTimer = useRef<ReturnType<typeof setTimeout> | null>(null);
  const [actualParseError, setActualParseError] = useState<string | null>(null);
  // What the chosen model needs beyond a horizon (null until known).
  const [inputs, setInputs] = useState<ForecastInputs | null>(null);
  const [copyNote, setCopyNote] = useState<string | null>(null);

  // Load available frequencies on mount
  useEffect(() => {
    getForecastFrequencies()
      .then(setFrequencies)
      .catch(() => {
        // Use defaults if API is unavailable
        setFrequencies([
          { id: 'auto', name: 'Auto', description: 'Automatically detect' },
          { id: 'D', name: 'Daily', description: 'Daily frequency' },
          { id: 'W', name: 'Weekly', description: 'Weekly frequency' },
          { id: 'MS', name: 'Monthly', description: 'Monthly frequency' },
          { id: 'QS', name: 'Quarterly', description: 'Quarterly frequency' },
          { id: 'YS', name: 'Yearly', description: 'Yearly frequency' },
        ]);
      });
  }, []);

  const handleNewDataFile = useCallback(async (file: File | null) => {
    setNewDataParseError(null);
    if (!file) {
      patch({ newDataRows: null, newDataFileName: null });
      return;
    }
    try {
      const text = await file.text();
      const rows = parseCsvToRecords(text);
      if (rows.length === 0) {
        throw new Error('CSV contained no data rows');
      }
      patch({ newDataRows: rows, newDataFileName: file.name });
    } catch (err) {
      patch({ newDataRows: null, newDataFileName: null });
      setNewDataParseError(err instanceof Error ? err.message : 'Failed to parse CSV');
    }
  }, [patch]);

  const handleActualFile = useCallback(async (file: File | null) => {
    setActualParseError(null);
    if (!file) {
      patch({ actualRows: null, actualFileName: null });
      return;
    }
    try {
      const text = await file.text();
      const rows = parseCsvToRecords(text);
      if (rows.length === 0) {
        throw new Error('CSV contained no data rows');
      }
      patch({ actualRows: rows, actualFileName: file.name });
    } catch (err) {
      patch({ actualRows: null, actualFileName: null });
      setActualParseError(err instanceof Error ? err.message : 'Failed to parse CSV');
    }
  }, [patch]);

  const schedulePreview = useCallback((value: string) => {
    if (previewTimer.current) {
      clearTimeout(previewTimer.current);
    }
    const text = value.trim();
    if (!workflowId || !text || /^\d+$/.test(text)) {
      setStepPreview(null);
      setPreviewError(null);
      return;
    }
    previewTimer.current = setTimeout(() => {
      previewHorizon({
        workflow_id: workflowId,
        h: text,
        model_id: modelId,
        group,
      })
        .then((body) => {
          setStepPreview(body.steps);
          setPreviewError(null);
        })
        .catch((err: unknown) => {
          setStepPreview(null);
          setPreviewError(err instanceof Error ? err.message : 'Could not count the horizon');
        });
    }, 300);
  }, [workflowId, modelId, group]);

  useEffect(() => {
    return () => {
      if (previewTimer.current) {
        clearTimeout(previewTimer.current);
      }
    };
  }, []);

  const handleHorizonChange = useCallback((value: string) => {
    patch({ horizon: value });
    schedulePreview(value);
  }, [patch, schedulePreview]);

  // Ask what the chosen model needs for this horizon, so the panel can say so
  // before a run. A failure here is not shown: Generate still explains itself.
  useEffect(() => {
    if (!workflowId) return undefined;
    let fields: ReturnType<typeof horizonFields>;
    try {
      fields = horizonFields(horizon);
    } catch {
      return undefined;
    }
    let cancelled = false;
    const timer = setTimeout(() => {
      getForecastInputs({ workflow_id: workflowId, ...fields, model_id: modelId, group })
        .then((body) => {
          if (!cancelled) setInputs(body);
        })
        .catch(() => {
          if (!cancelled) setInputs(null);
        });
    }, 300);
    return () => {
      cancelled = true;
      clearTimeout(timer);
    };
  }, [workflowId, modelId, group, horizon]);

  const needsPredictors = inputs != null && inputs.predictors.length > 0;
  const holdBlocked = needsPredictors ? holdLastBlockedReason(inputs) : null;
  const useHeldRows = holdLast && needsPredictors && holdBlocked === null;

  const handleGenerate = useCallback(async () => {
    setLoading(true);
    patch({ error: null });
    setCopyNote(null);

    try {
      const forecastResult = await generateForecast({
        workflow_id: workflowId,
        ...horizonFields(horizon),
        frequency,
        model_id: modelId,
        group,
        new_data: useHeldRows && inputs ? holdLastRows(inputs) : (newDataRows ?? undefined),
        conf_interval: coverage ? Number(coverage) : undefined,
        conf_method:
          coverage && (confMethod === 'conformal_split' || confMethod === 'conformal_default')
            ? confMethod
            : undefined,
        keep_data: keepData || undefined,
        arrange_index: arrangeIndex || undefined,
        actual_data: actualRows ?? undefined,
      });
      patch({ result: forecastResult, resultHeldLast: useHeldRows, error: null });
    } catch (err) {
      const message = err instanceof Error ? err.message : 'Failed to generate forecast';
      patch({ error: message, result: null, resultHeldLast: false });
    } finally {
      setLoading(false);
    }
  }, [
    patch,
    workflowId,
    horizon,
    frequency,
    modelId,
    group,
    newDataRows,
    useHeldRows,
    inputs,
    coverage,
    confMethod,
    keepData,
    arrangeIndex,
    actualRows,
  ]);

  const handleDownloadTemplate = useCallback(() => {
    if (inputs) downloadCSV(templateCsv(inputs), 'future_predictors_template.csv');
  }, [inputs]);

  const handleDownloadForecast = useCallback(() => {
    if (result) downloadCSV(forecastCsv(result), `forecast_${result.model_id}.csv`);
  }, [result]);

  const handleCopyForecast = useCallback(async () => {
    if (!result) return;
    try {
      // Tab-separated, so a paste lands in spreadsheet columns.
      await navigator.clipboard.writeText(forecastCsv(result, '\t'));
      setCopyNote('Copied. Paste into a spreadsheet or a document.');
    } catch {
      setCopyNote('The browser did not allow copying. Use Download CSV.');
    }
  }, [result]);

  const outcomeName = result?.outcome || 'Value';

  // Subscribe to the active Orbital palette so the data-mark colours derived
  // below (historical/forecast lines, interval fill) re-render on a palette
  // switch, not just the chrome SafePlot themes automatically. `usePlotlyThemeLayout`
  // observes the live `data-orbital-theme` DOM attribute, so calling it here makes
  // this component re-render exactly when the tokens `getPlotlySemanticColors`
  // reads actually change.
  usePlotlyThemeLayout();
  const semanticColors = getPlotlySemanticColors();

  const plotData: Plotly.Data[] = [];
  const plotLayout: Partial<Plotly.Layout> = {
    autosize: true,
    height: 400,
    margin: { l: 60, r: 30, t: 40, b: 60 },
    xaxis: {
      title: 'Date',
      showgrid: true,
    },
    yaxis: {
      title: outcomeName,
      showgrid: true,
    },
    legend: {
      orientation: 'h' as const,
      y: -0.2,
      x: 0.5,
      xanchor: 'center' as const,
    },
    hovermode: 'x unified' as const,
  };

  if (result) {
    if (result.reference_dates && result.reference_values) {
      plotData.push({
        x: result.reference_dates,
        y: result.reference_values,
        type: 'scatter',
        mode: 'lines',
        name: 'Reference actuals',
        line: { color: semanticColors.neutral, width: 2 },
      });
    }

    // Historical actuals
    if (result.historical_dates && result.historical_values) {
      plotData.push({
        x: result.historical_dates,
        y: result.historical_values,
        type: 'scatter',
        mode: 'lines',
        name: result.outcome ? `Observed ${result.outcome}` : 'Observed',
        line: { color: semanticColors.neutral, width: 2 },
      });
    }

    // Forecast line
    plotData.push({
      x: result.dates,
      y: result.predictions,
      type: 'scatter',
      mode: 'lines+markers',
      // Two lines: on one line this legend entry ran past the right edge of a
      // 390px-wide chart and lost its closing words.
      name: resultHeldLast ? 'Scenario forecast<br>(predictors held at last value)' : 'Forecast',
      line: { color: semanticColors.positive, width: 2.5, dash: 'dash' },
      marker: { size: 5, color: semanticColors.positive },
    });

    // Confidence band
    if (result.lower && result.upper) {
      plotData.push({
        x: [...result.dates, ...result.dates.slice().reverse()],
        y: [...result.upper, ...result.lower.slice().reverse()],
        type: 'scatter',
        fill: 'toself',
        // Translucent forecast-colour fill (~12% alpha) for the interval band.
        fillcolor: `${semanticColors.positive}1f`,
        line: { color: 'transparent' },
        name: 'Prediction Interval',
        showlegend: true,
        hoverinfo: 'skip',
      });
    }

    // Connect historical to forecast with a bridge line
    if (result.historical_dates && result.historical_values && historyLeadsIntoForecast(result)) {
      const lastHistDate = result.historical_dates[result.historical_dates.length - 1];
      const lastHistVal = result.historical_values[result.historical_values.length - 1];
      const firstFcDate = result.dates[0];
      const firstFcVal = result.predictions[0];

      plotData.push({
        x: [lastHistDate, firstFcDate],
        y: [lastHistVal, firstFcVal],
        type: 'scatter',
        mode: 'lines',
        line: { color: semanticColors.positive, width: 1.5, dash: 'dot' },
        showlegend: false,
        hoverinfo: 'skip',
      });
    }

    if (result.origin) {
      plotLayout.shapes = [
        {
          type: 'line',
          xref: 'x',
          yref: 'paper',
          x0: result.origin,
          x1: result.origin,
          y0: 0,
          y1: 1,
          line: { color: semanticColors.neutral, width: 1, dash: 'dot' },
        },
      ];
    }
  }

  return (
    <Card title="Forecast" className="w-full">
      {/* H-P1-65: orientation layout is carried by these named/utility classes on the
          panel's own elements (rail on the left in landscape, stacked in portrait) instead
          of a <style> in ForecastTab that matched Tailwind utility class names. */}
      <div className="space-y-4 landscape:grid landscape:grid-cols-[minmax(0,280px)_minmax(0,1fr)] landscape:items-start landscape:gap-x-4 landscape:space-y-0 landscape:gap-y-4 landscape:[&>:not(.ipad-forecast-rail)]:col-start-2">
        {/* Controls */}
        <div className="ipad-forecast-rail ipad-portrait-stack flex flex-wrap items-end gap-4 landscape:col-start-1 landscape:row-span-8 landscape:flex-col landscape:items-stretch landscape:self-start landscape:sticky landscape:top-[var(--chrome-header)]">
          {/* Horizon input */}
          <div className="ipad-portrait-full flex flex-col gap-1">
            <label
              htmlFor="forecast-horizon"
              className="text-xs font-medium text-[var(--text-secondary)]"
            >
              Horizon (steps)
            </label>
            <input
              id="forecast-horizon"
              type="text"
              inputMode="text"
              value={horizon}
              onChange={(e) => handleHorizonChange(e.target.value)}
              placeholder="12 or 1 year"
              className="form-control form-hit w-36 rounded-md border border-[var(--border-primary)] bg-[var(--bg-primary)] px-3 py-1.5 text-sm text-[var(--text-primary)] focus:outline-none focus:ring-2 focus:ring-[var(--ring)]"
            />
            {(() => {
              const text = horizon.trim();
              const integerSteps = /^\d+$/.test(text) ? Number(text) : null;
              const shown =
                integerSteps != null && integerSteps >= 1 && integerSteps <= 365
                  ? integerSteps
                  : stepPreview;
              if (shown == null) return null;
              return (
                <span data-testid="forecast-step-preview" className="text-xs text-[var(--text-secondary)]">
                  {shown} steps
                </span>
              );
            })()}
            {previewError && (
              <span role="alert" className="text-xs text-[var(--destructive-text)]">
                {previewError}
              </span>
            )}
          </div>

          <div className="flex flex-col gap-1">
            <label
              htmlFor="forecast-coverage"
              className="text-xs font-medium text-[var(--text-secondary)]"
            >
              Interval coverage
            </label>
            <select
              id="forecast-coverage"
              value={coverage}
              onChange={(e) => patch({ coverage: e.target.value })}
              className="form-control form-hit rounded-md border border-[var(--border-primary)] bg-[var(--bg-primary)] px-3 py-1.5 text-sm text-[var(--text-primary)] focus:outline-none focus:ring-2 focus:ring-[var(--ring)]"
            >
              <option value="">None</option>
              <option value="0.8">80%</option>
              <option value="0.9">90%</option>
              <option value="0.95">95%</option>
            </select>
          </div>

          {coverage && (
            <div className="flex flex-col gap-1">
              <label
                htmlFor="forecast-conf-method"
                className="text-xs font-medium text-[var(--text-secondary)]"
              >
                Interval method
              </label>
              <select
                id="forecast-conf-method"
                value={confMethod}
                onChange={(e) => patch({ confMethod: e.target.value })}
                className="form-control form-hit rounded-md border border-[var(--border-primary)] bg-[var(--bg-primary)] px-3 py-1.5 text-sm text-[var(--text-primary)] focus:outline-none focus:ring-2 focus:ring-[var(--ring)]"
              >
                <option value="">Auto</option>
                <option value="conformal_split">Split conformal</option>
                <option value="conformal_default">Conformal default</option>
              </select>
            </div>
          )}

          {/* Frequency selector */}
          <div className="flex flex-col gap-1">
            <label
              htmlFor="forecast-frequency"
              className="text-xs font-medium text-[var(--text-secondary)]"
            >
              Frequency
            </label>
            <select
              id="forecast-frequency"
              value={frequency}
              onChange={(e) => patch({ frequency: e.target.value })}
              className="form-control form-hit rounded-md border border-[var(--border-primary)] bg-[var(--bg-primary)] px-3 py-1.5 text-sm text-[var(--text-primary)] focus:outline-none focus:ring-2 focus:ring-[var(--ring)]"
            >
              {frequencies.map((f) => (
                <option key={f.id} value={f.id}>
                  {f.name}
                </option>
              ))}
            </select>
          </div>

          {/* Optional future predictors CSV for exogenous models */}
          <div className="flex flex-col gap-1 min-w-[12rem]">
            <label
              htmlFor="forecast-new-data"
              className="text-xs font-medium text-[var(--text-secondary)]"
            >
              Future predictors (CSV)
            </label>
            <input
              id="forecast-new-data"
              type="file"
              accept=".csv,text/csv"
              disabled={useHeldRows}
              onChange={(e) => handleNewDataFile(e.target.files?.[0] ?? null)}
              className="form-control form-hit block w-full text-xs text-[var(--text-secondary)] file:mr-2 file:rounded-md file:border-0 file:bg-[var(--surface)] file:px-3 file:py-2 file:text-xs file:font-medium file:text-[var(--on-surface)] disabled:opacity-50"
            />
            {newDataFileName && (
              <span className="text-xs text-[var(--muted)]" data-testid="forecast-new-data-file">
                {newDataFileName} · {newDataRows?.length ?? 0} rows{' '}
                <button
                  type="button"
                  className="underline"
                  onClick={() => patch({ newDataRows: null, newDataFileName: null })}
                >
                  Remove
                </button>
              </span>
            )}
            {useHeldRows && (
              <span className="text-xs text-[var(--muted)]">
                Not used while predictors are held at their last value.
              </span>
            )}
            {newDataParseError && (
              <span className="text-xs text-[var(--destructive-text)]">{newDataParseError}</span>
            )}
          </div>

          <div className="flex flex-col gap-1 min-w-[12rem]">
            <label
              htmlFor="forecast-actual-data"
              className="text-xs font-medium text-[var(--text-secondary)]"
            >
              Reference actuals (CSV)
            </label>
            <input
              id="forecast-actual-data"
              type="file"
              accept=".csv,text/csv"
              onChange={(e) => handleActualFile(e.target.files?.[0] ?? null)}
              className="form-control form-hit block w-full text-xs text-[var(--text-secondary)] file:mr-2 file:rounded-md file:border-0 file:bg-[var(--surface)] file:px-3 file:py-2 file:text-xs file:font-medium file:text-[var(--on-surface)]"
            />
            {actualFileName && (
              <span className="text-xs text-[var(--muted)]">
                {actualFileName} · {actualRows?.length ?? 0} rows{' '}
                <button
                  type="button"
                  className="underline"
                  onClick={() => patch({ actualRows: null, actualFileName: null })}
                >
                  Remove
                </button>
              </span>
            )}
            {actualParseError && (
              <span className="text-xs text-[var(--destructive-text)]">{actualParseError}</span>
            )}
          </div>

          <details className="text-sm text-[var(--text-secondary)]">
            <summary className="shell-hit inline-flex cursor-pointer items-center text-xs font-medium">Advanced</summary>
            <div className="mt-2 flex flex-col gap-1">
              <label htmlFor="forecast-keep-data" className="form-switch-hit flex items-center gap-2">
                <input
                  id="forecast-keep-data"
                  type="checkbox"
                  checked={keepData}
                  onChange={(e) => patch({ keepData: e.target.checked })}
                />
                Keep source columns
              </label>
              <label htmlFor="forecast-arrange-index" className="form-switch-hit flex items-center gap-2">
                <input
                  id="forecast-arrange-index"
                  type="checkbox"
                  checked={arrangeIndex}
                  onChange={(e) => patch({ arrangeIndex: e.target.checked })}
                />
                Arrange actuals first
              </label>
            </div>
          </details>

          {/* Generate button */}
          <button
            onClick={handleGenerate}
            disabled={loading || !workflowId || Boolean(newDataParseError) || Boolean(actualParseError)}
            className="shell-hit ipad-portrait-full justify-center flex items-center gap-2 rounded-md bg-[var(--primary)] px-4 py-1.5 text-sm font-medium text-[var(--on-primary)] hover:bg-[var(--primary-hover)] disabled:opacity-50 disabled:cursor-not-allowed transition-colors"
          >
            {loading ? (
              <Loader2 className="h-4 w-4 animate-spin" />
            ) : (
              <TrendingUp className="h-4 w-4" />
            )}
            {loading ? 'Generating...' : 'Generate Forecast'}
          </button>

          {/* Reset button */}
          {result && (
            <button
              onClick={() => patch({ result: null, error: null, resultHeldLast: false })}
              className="shell-hit ipad-portrait-full justify-center flex items-center gap-1 rounded-md border border-[var(--border-primary)] px-3 py-1.5 text-sm text-[var(--text-secondary)] hover:text-[var(--text-primary)] transition-colors"
            >
              <RefreshCw className="h-3.5 w-3.5" />
              Reset
            </button>
          )}
        </div>

        {needsPredictors && inputs && (
          <div
            data-testid="forecast-inputs-needed"
            className="rounded-md border border-[var(--border-primary)] bg-[var(--bg-primary)] px-3 py-2 text-sm text-[var(--text-primary)] space-y-2"
          >
            <p>{futureInputsSentence(inputs)}</p>
            <p className="text-xs text-[var(--text-secondary)]">
              {inputs.future_dates.length > 0
                ? `The forecast dates run from ${inputs.future_dates[0]} to ${inputs.future_dates[inputs.future_dates.length - 1]}`
                : 'The forecast dates could not be worked out from the fitted data'}
              {inputs.last_date ? `; the data this model was fitted on ends at ${inputs.last_date}.` : '.'}
              {inputs.observed_end && inputs.last_date && inputs.observed_end > inputs.last_date
                ? ` The file runs to ${inputs.observed_end}: the run held later rows back for testing, so the first forecast dates are ones it has observed.`
                : ''}
              {recordedThrough(inputs)
                ? ` The template and the held rows use the file's own predictor values through ${recordedThrough(inputs)}.`
                : ''}
              {' '}Fill in the template and upload it as the future predictors file, or hold the
              predictors at their last value.
            </p>
            <div className="flex flex-wrap items-center gap-3">
              <button
                type="button"
                onClick={handleDownloadTemplate}
                className="shell-hit inline-flex items-center gap-1 rounded-md border border-[var(--border-primary)] px-3 py-1.5 text-sm text-[var(--text-primary)] hover:bg-[var(--surface)] transition-colors"
              >
                <Download className="h-3.5 w-3.5" />
                Download template CSV
              </button>
              <label htmlFor="forecast-hold-last" className="form-switch-hit flex items-center gap-2">
                <input
                  id="forecast-hold-last"
                  type="checkbox"
                  checked={holdLast}
                  disabled={holdBlocked !== null}
                  onChange={(e) => patch({ holdLast: e.target.checked })}
                />
                Hold each predictor at its last value
              </label>
            </div>
            {holdBlocked ? (
              <p className="text-xs text-[var(--text-secondary)]">{holdBlocked}</p>
            ) : (
              holdLast && (
                <p className="text-xs text-[var(--text-secondary)]" data-testid="forecast-hold-note">
                  {heldScenarioNote(inputs.last_date, recordedThrough(inputs))}
                </p>
              )
            )}
          </div>
        )}

        {result?.origin && (
          <p data-testid="forecast-origin" className="text-sm text-[var(--text-secondary)]">
            Origin {result.origin}
          </p>
        )}

        {/* Error display */}
        {error && (() => {
          const isExogDiagnostic = isMissingPredictorsError(error);
          return (
            <div
              role="alert"
              className={
                isExogDiagnostic
                  ? 'rounded-md border border-[color-mix(in_srgb,var(--warning)_30%,transparent)] bg-[color-mix(in_srgb,var(--warning)_10%,transparent)] px-3 py-2 text-sm text-[var(--warning-text)]'
                  : 'flex items-center gap-2 rounded-md border border-[color-mix(in_srgb,var(--destructive)_30%,transparent)] bg-[color-mix(in_srgb,var(--destructive)_10%,transparent)] px-3 py-2 text-sm text-[var(--destructive-text)]'
              }
            >
              {isExogDiagnostic ? (
                <div>
                  <div className="flex items-center gap-2 mb-1 font-medium">
                    <AlertCircle className="h-4 w-4 flex-shrink-0" />
                    <span>This model needs future predictor values</span>
                  </div>
                  <p className="text-xs leading-relaxed">{error}</p>
                  <p className="text-xs mt-1.5">
                    Upload a future predictors file above, or tick &quot;Hold each predictor at
                    its last value&quot;, then generate again.
                  </p>
                </div>
              ) : (
                <>
                  <AlertCircle className="h-4 w-4 flex-shrink-0" />
                  <span>{error}</span>
                </>
              )}
            </div>
          );
        })()}

        {/* Results */}
        {result && (
          <div className="space-y-3">
            {/* Summary stats */}
            <div className="flex flex-wrap gap-4 text-sm">
              <div className="rounded-md bg-[var(--bg-primary)] px-3 py-1.5">
                <span className="text-[var(--text-secondary)]">Model: </span>
                <span className="font-medium text-[var(--text-primary)]">{result.model_id}</span>
              </div>
              <div className="rounded-md bg-[var(--bg-primary)] px-3 py-1.5" data-testid="forecast-result-horizon">
                <span className="text-[var(--text-secondary)]">Horizon: </span>
                <span className="font-medium text-[var(--text-primary)]">{result.horizon} steps</span>
              </div>
              <div className="rounded-md bg-[var(--bg-primary)] px-3 py-1.5">
                <span className="text-[var(--text-secondary)]">Frequency: </span>
                <span className="font-medium text-[var(--text-primary)]" data-testid="forecast-frequency">
                  {frequencyLabel(result.frequency)}
                </span>
              </div>
              {result.coverage != null && (
                <div className="rounded-md bg-[var(--bg-primary)] px-3 py-1.5" data-testid="forecast-coverage">
                  <span className="text-[var(--text-secondary)]">Coverage: </span>
                  <span className="font-medium text-[var(--text-primary)]">{coverageLabel(result.coverage)}</span>
                </div>
              )}
              {result.lower && result.upper && (
                <div className="rounded-md bg-[var(--bg-primary)] px-3 py-1.5" data-testid="forecast-intervals">
                  <span className="text-[var(--text-secondary)]">Intervals: </span>
                  <span className="font-medium text-[var(--success-text)]">Available</span>
                </div>
              )}
            </div>

            {forecastOverlapNote(result.dates, result.fitted_end, result.observed_end) && (
              <p
                data-testid="forecast-overlap-note"
                className="rounded-md border border-[color-mix(in_srgb,var(--warning)_30%,transparent)] bg-[color-mix(in_srgb,var(--warning)_10%,transparent)] px-3 py-2 text-sm text-[var(--warning-text)]"
              >
                {forecastOverlapNote(result.dates, result.fitted_end, result.observed_end)}
              </p>
            )}

            {resultHeldLast && (
              <p
                data-testid="forecast-scenario-note"
                className="rounded-md border border-[color-mix(in_srgb,var(--warning)_30%,transparent)] bg-[color-mix(in_srgb,var(--warning)_10%,transparent)] px-3 py-2 text-sm text-[var(--warning-text)]"
              >
                {heldScenarioNote(inputs?.last_date, inputs ? recordedThrough(inputs) : null)}
              </p>
            )}

            {/* Chart */}
            <div className="ipad-landscape-bleed rounded-md border border-[var(--border-primary)] bg-[var(--bg-primary)] p-2">
              <SafePlot
                data={plotData}
                layout={plotLayout}
                config={{
                  responsive: true,
                  displayModeBar: true,
                  displaylogo: false,
                  modeBarButtonsToRemove: ['lasso2d', 'select2d'],
                }}
                useResizeHandler
                style={{ width: '100%', height: '400px' }}
              />
            </div>

            {/* Values */}
            <div className="space-y-2" data-testid="forecast-values">
              <div className="flex flex-wrap items-center gap-2">
                <h3 className="text-sm font-medium text-[var(--text-primary)] flex-1">
                  Forecast values{result.outcome ? `: ${result.outcome}` : ''}
                </h3>
                <button
                  type="button"
                  onClick={handleDownloadForecast}
                  className="shell-hit inline-flex items-center gap-1 rounded-md border border-[var(--border-primary)] px-3 py-1.5 text-sm text-[var(--text-primary)] hover:bg-[var(--surface)] transition-colors"
                >
                  <Download className="h-3.5 w-3.5" />
                  Download CSV
                </button>
                <button
                  type="button"
                  onClick={handleCopyForecast}
                  className="shell-hit inline-flex items-center gap-1 rounded-md border border-[var(--border-primary)] px-3 py-1.5 text-sm text-[var(--text-primary)] hover:bg-[var(--surface)] transition-colors"
                >
                  <Copy className="h-3.5 w-3.5" />
                  Copy
                </button>
              </div>
              {copyNote && (
                <p role="status" className="text-xs text-[var(--text-secondary)]">{copyNote}</p>
              )}
              <div className="max-h-80 overflow-auto rounded-md border border-[var(--border-primary)]">
                <table className="w-full text-sm">
                  <thead className="sticky top-0 bg-[var(--bg-primary)] text-left text-[var(--text-secondary)]">
                    <tr>
                      <th scope="col" className="px-3 py-1.5 font-medium">Date</th>
                      <th scope="col" className="px-3 py-1.5 font-medium text-right">Forecast</th>
                      {hasInterval(result) && (
                        <>
                          <th scope="col" className="px-3 py-1.5 font-medium text-right">Lower</th>
                          <th scope="col" className="px-3 py-1.5 font-medium text-right">Upper</th>
                        </>
                      )}
                    </tr>
                  </thead>
                  <tbody>
                    {forecastTableRows(result).map((row) => (
                      <tr key={row.date} className="border-t border-[var(--border-primary)]">
                        <td className="px-3 py-1 text-[var(--text-primary)]">{row.date}</td>
                        <td className="px-3 py-1 text-right tabular-nums text-[var(--text-primary)]">
                          {formatNumber(row.forecast)}
                        </td>
                        {hasInterval(result) && (
                          <>
                            <td className="px-3 py-1 text-right tabular-nums text-[var(--text-secondary)]">
                              {formatNumber(row.lower)}
                            </td>
                            <td className="px-3 py-1 text-right tabular-nums text-[var(--text-secondary)]">
                              {formatNumber(row.upper)}
                            </td>
                          </>
                        )}
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          </div>
        )}

        {/* Empty state */}
        {!result && !loading && !error && (
          <div className="flex flex-col items-center justify-center py-12 text-center text-[var(--text-secondary)]">
            <TrendingUp className="h-10 w-10 mb-3 opacity-40" />
            <p className="text-sm">
              Set the horizon (an integer, or a phrase such as 1 year), an optional
              interval coverage, and reference actuals, then click Generate Forecast.
            </p>
          </div>
        )}
      </div>
    </Card>
  );
}
