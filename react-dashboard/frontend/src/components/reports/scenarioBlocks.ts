/**
 * Forecast and scenario blocks of a report.
 *
 * A block is a snapshot: the forecast last run on the Forecast tab, the
 * What-If scenario last set on the What-If tab, or the result last found on
 * the Optimise tab, copied into the report when the tile is added. The tabs
 * keep that work for the session only; the copy stays with the report, so the
 * report and its export show the numbers the analyst saw, and say when they
 * were taken. Nothing here recomputes a block after it was captured.
 */

import { getFeatureMetadata, whatIfPredict, type OptimizeResponse } from '../../api/whatif';
import { getDefaultValue } from '../../hooks/useWhatIfPrediction';
import { asOfBody } from '../../services/asOf';
import {
  applyRetainedValues,
  scoringKey,
  selectionKey,
  type ForecastSession,
  type OptimiseSession,
  type ScenarioSessionState,
} from '../../store/scenarioSessionStore';
import { useWorkflowStore } from '../../store/workflowStore';
import { formatNumber } from '../../utils/numberFormat';

export type ScenarioKind = 'forecast' | 'whatif' | 'optimise';

/** Rows a block keeps. A longer forecast or history is cut, and the block says so. */
export const MAX_FORECAST_ROWS = 500;
export const MAX_HISTORY_ROWS = 200;
export const MAX_SCENARIO_INPUTS = 100;

interface BlockBase {
  jobId: string;
  modelId: string | null;
  group: string | null;
  /** ISO time the block was copied into the report. */
  capturedAt: string;
}

export interface ForecastBlock extends BlockBase {
  kind: 'forecast';
  outcome: string | null;
  frequency: string;
  horizon: number;
  coverage: number | null;
  /** Predictors were held at their last value: a scenario, not a forecast of them. */
  heldLast: boolean;
  dates: string[];
  predictions: number[];
  lower: Array<number | null> | null;
  upper: Array<number | null> | null;
  history: { dates: string[]; values: number[] };
  /** Forecast rows left out of the block. */
  rowsLeftOut: number;
}

export interface ScenarioInput {
  name: string;
  baseline: string;
  value: string;
}

export interface WhatIfBlock extends BlockBase {
  kind: 'whatif';
  outcome: string | null;
  changes: ScenarioInput[];
  /** Changed inputs left out of the block. */
  changesLeftOut: number;
  prediction: number;
  lower: number | null;
  upper: number | null;
  baselinePrediction: number | null;
  delta: number | null;
}

export interface OptimiseBlock extends BlockBase {
  kind: 'optimise';
  objective: 'maximize' | 'minimize' | 'target';
  target: number | null;
  inputs: Array<{ name: string; value: string; range: string }>;
  inputsLeftOut: number;
  predicted: number | null;
  baselinePredicted: number | null;
  improvement: number | null;
  converged: boolean;
  method: string;
  warnings: string[];
}

export type ScenarioBlock = ForecastBlock | WhatIfBlock | OptimiseBlock;

export const SCENARIO_LABELS: Record<ScenarioKind, string> = {
  forecast: 'Forecast',
  whatif: 'What-If Scenario',
  optimise: 'Optimisation Result',
};

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value);
}

const finite = (value: unknown): value is number => typeof value === 'number' && Number.isFinite(value);

/** A value as the report shows it: a number at the dashboard's precision, text as it is. */
export function valueText(value: unknown): string {
  if (finite(value)) return formatNumber(value);
  if (typeof value === 'string' && value !== '') return value;
  if (typeof value === 'boolean') return value ? 'true' : 'false';
  return '-';
}

/** A block read back from storage: only a well-formed one is shown. */
export function asScenarioBlock(value: unknown): ScenarioBlock | null {
  if (!isRecord(value) || typeof value.jobId !== 'string' || typeof value.capturedAt !== 'string') return null;
  if (value.kind === 'forecast') {
    const ok =
      Array.isArray(value.dates) &&
      Array.isArray(value.predictions) &&
      value.dates.length === value.predictions.length &&
      isRecord(value.history);
    return ok ? (value as unknown as ForecastBlock) : null;
  }
  if (value.kind === 'whatif') {
    return Array.isArray(value.changes) && finite(value.prediction) ? (value as unknown as WhatIfBlock) : null;
  }
  if (value.kind === 'optimise') {
    return Array.isArray(value.inputs) && Array.isArray(value.warnings) ? (value as unknown as OptimiseBlock) : null;
  }
  return null;
}

// ---------------------------------------------------------------------------
// What the session holds for a run
// ---------------------------------------------------------------------------

type Sessions = Pick<ScenarioSessionState, 'forecast' | 'whatIf' | 'optimise' | 'selection'>;

export interface ScenarioSource {
  kind: ScenarioKind;
  available: boolean;
  /** Why the block cannot be added, when it cannot. */
  reason: string | null;
}

function splitKey(key: string): { modelId: string | null; group: string | null } {
  const [, modelId = '', group = ''] = key.split('\u0000');
  return { modelId: modelId || null, group: group || null };
}

/** The session key of a run to read: the tab's own selection first, else the first one that holds work. */
function sessionKeyFor<T>(
  sessions: Sessions,
  tab: 'whatif' | 'optimise',
  jobId: string,
  store: Record<string, T>,
  holdsWork: (entry: T) => boolean,
): string | null {
  const chosen = sessions.selection[selectionKey(tab, jobId)];
  if (chosen) {
    const key = scoringKey(jobId, chosen.modelId, chosen.group);
    if (store[key] !== undefined && holdsWork(store[key])) return key;
  }
  const prefix = `${jobId}\u0000`;
  return Object.keys(store).find((key) => key.startsWith(prefix) && holdsWork(store[key])) ?? null;
}

export function whatIfSessionKey(sessions: Sessions, jobId: string): string | null {
  return sessionKeyFor(sessions, 'whatif', jobId, sessions.whatIf, (values) => Object.keys(values).length > 0);
}

export function optimiseSessionKey(sessions: Sessions, jobId: string): string | null {
  return sessionKeyFor(sessions, 'optimise', jobId, sessions.optimise, (entry) => entry.result !== null);
}

/** Which blocks the open run can give a report right now, and why not otherwise. */
export function scenarioSources(sessions: Sessions, jobId: string | null): ScenarioSource[] {
  if (!jobId) {
    const reason = 'Open a run first.';
    return (['forecast', 'whatif', 'optimise'] as const).map((kind) => ({ kind, available: false, reason }));
  }
  const forecast = sessions.forecast[jobId]?.result ?? null;
  return [
    {
      kind: 'forecast',
      available: forecast !== null,
      reason: forecast ? null : 'Run a forecast on the Forecast tab first.',
    },
    {
      kind: 'whatif',
      available: whatIfSessionKey(sessions, jobId) !== null,
      reason: whatIfSessionKey(sessions, jobId) ? null : 'Change an input on the What-If tab first.',
    },
    {
      kind: 'optimise',
      available: optimiseSessionKey(sessions, jobId) !== null,
      reason: optimiseSessionKey(sessions, jobId) ? null : 'Run an optimisation on the Optimise tab first.',
    },
  ];
}

// ---------------------------------------------------------------------------
// Capturing a block
// ---------------------------------------------------------------------------

function band(values: number[] | undefined, keep: number): Array<number | null> | null {
  if (!Array.isArray(values) || values.length === 0) return null;
  return values.slice(0, keep).map((value) => (finite(value) ? value : null));
}

/** The forecast of a session as a block, or null when the session holds none. */
export function forecastBlock(jobId: string, session: ForecastSession | undefined, now: Date): ForecastBlock | null {
  const result = session?.result;
  if (!session || !result || result.dates.length === 0 || result.dates.length !== result.predictions.length) {
    return null;
  }
  const keep = Math.min(result.dates.length, MAX_FORECAST_ROWS);
  const historyDates = result.historical_dates ?? [];
  const historyValues = result.historical_values ?? [];
  const historyRows = Math.min(historyDates.length, historyValues.length);
  const from = Math.max(0, historyRows - MAX_HISTORY_ROWS);
  return {
    kind: 'forecast',
    jobId,
    modelId: result.model_id || session.modelId,
    group: session.group,
    capturedAt: now.toISOString(),
    outcome: result.outcome ?? null,
    frequency: result.frequency,
    horizon: result.horizon,
    coverage: finite(result.coverage) ? result.coverage : null,
    heldLast: session.resultHeldLast,
    dates: result.dates.slice(0, keep),
    predictions: result.predictions.slice(0, keep),
    lower: band(result.lower, keep),
    upper: band(result.upper, keep),
    history: { dates: historyDates.slice(from, historyRows), values: historyValues.slice(from, historyRows) },
    rowsLeftOut: result.dates.length - keep,
  };
}

function rangeText(bound: { low?: number; high?: number; levels?: Array<string | number> } | undefined): string {
  if (!bound) return '-';
  if (Array.isArray(bound.levels) && bound.levels.length > 0) return bound.levels.map(String).join(', ');
  if (finite(bound.low) && finite(bound.high)) return `${formatNumber(bound.low)} to ${formatNumber(bound.high)}`;
  return '-';
}

/** The optimisation of a session as a block, or null when the session holds no result. */
export function optimiseBlock(
  jobId: string,
  key: string,
  session: OptimiseSession | undefined,
  now: Date,
): OptimiseBlock | null {
  const result: OptimizeResponse | null = session?.result ?? null;
  if (!session || !result) return null;
  const names = Object.keys(result.best_inputs);
  const target = Number(session.target);
  return {
    kind: 'optimise',
    jobId,
    ...splitKey(key),
    modelId: result.model_id ?? splitKey(key).modelId,
    capturedAt: now.toISOString(),
    objective: session.objective,
    target: session.objective === 'target' && session.target.trim() !== '' && Number.isFinite(target) ? target : null,
    inputs: names.slice(0, MAX_SCENARIO_INPUTS).map((name) => ({
      name,
      value: valueText(result.best_inputs[name]),
      range: rangeText(session.resultVars[name]),
    })),
    inputsLeftOut: Math.max(0, names.length - MAX_SCENARIO_INPUTS),
    predicted: finite(result.predicted) ? result.predicted : null,
    baselinePredicted: finite(result.baseline_predicted) ? result.baseline_predicted : null,
    improvement: finite(result.improvement) ? result.improvement : null,
    converged: result.converged,
    method: result.method,
    warnings: result.warnings.slice(0, 10),
  };
}

/**
 * The What-If scenario of a session as a block. The tab keeps only the inputs
 * that were changed, so the scenario is scored once more here, the way the
 * tab scores it: the model's baseline values with the changes laid over them.
 */
export async function captureWhatIfBlock(
  jobId: string,
  key: string,
  retained: Record<string, unknown> | undefined,
  now: Date,
): Promise<WhatIfBlock | null> {
  if (!retained || Object.keys(retained).length === 0) return null;
  const { modelId, group } = splitKey(key);
  const data = useWorkflowStore.getState().dataConfig;
  const snapshot = asOfBody(data.asOf, data.dateColumn, data.groupColumn);
  const metadata = snapshot
    ? await getFeatureMetadata(jobId, modelId ?? undefined, group ?? undefined, snapshot)
    : await getFeatureMetadata(jobId, modelId ?? undefined, group ?? undefined);
  const defaults: Record<string, unknown> = {};
  for (const feature of metadata.features) {
    if (feature.type !== 'datetime') defaults[feature.name] = getDefaultValue(feature);
  }
  const features = applyRetainedValues(defaults, retained);
  const changed = Object.keys(defaults).filter((name) => features[name] !== defaults[name]);
  if (changed.length === 0) return null;
  const scored = await whatIfPredict({
    workflow_id: jobId,
    model_id: modelId,
    group_val: group,
    features,
    baseline_features: defaults,
    include_intervals: true,
    alpha: 0.05,
    ...(snapshot ?? {}),
  });
  return {
    kind: 'whatif',
    jobId,
    modelId: scored.model_id || modelId,
    group,
    capturedAt: now.toISOString(),
    outcome: metadata.outcome || null,
    changes: changed.slice(0, MAX_SCENARIO_INPUTS).map((name) => ({
      name,
      baseline: valueText(defaults[name]),
      value: valueText(features[name]),
    })),
    changesLeftOut: Math.max(0, changed.length - MAX_SCENARIO_INPUTS),
    prediction: scored.prediction,
    lower: finite(scored.prediction_lower) ? scored.prediction_lower : null,
    upper: finite(scored.prediction_upper) ? scored.prediction_upper : null,
    baselinePrediction: finite(scored.baseline_prediction) ? scored.baseline_prediction : null,
    delta: finite(scored.delta) ? scored.delta : null,
  };
}

// ---------------------------------------------------------------------------
// What a block says
// ---------------------------------------------------------------------------

export interface BlockTable {
  columns: string[];
  rows: string[][];
  note: string | null;
}

function capturedText(block: BlockBase): string {
  const when = new Date(block.capturedAt);
  const time = Number.isNaN(when.getTime())
    ? block.capturedAt
    : when.toLocaleString(undefined, { day: 'numeric', month: 'short', year: 'numeric', hour: '2-digit', minute: '2-digit' });
  const from = [block.modelId ? `model ${block.modelId}` : null, block.group ? `group ${block.group}` : null]
    .filter(Boolean)
    .join(', ');
  return `Copied into the report on ${time}${from ? `, from ${from}` : ''}. It does not change when the tab does.`;
}

const signed = (value: number): string => `${value > 0 ? '+' : ''}${formatNumber(value)}`;

/** The block's facts as label and value pairs, in reading order. */
export function blockFacts(block: ScenarioBlock): Array<[string, string]> {
  if (block.kind === 'forecast') {
    const facts: Array<[string, string]> = [
      ['Outcome', block.outcome ?? 'Not recorded'],
      ['Periods ahead', String(block.horizon)],
      ['From', block.dates[0] ?? '-'],
      ['To', block.dates[block.dates.length - 1] ?? '-'],
    ];
    if (block.coverage !== null && block.lower && block.upper) {
      facts.push(['Interval', `${formatNumber(block.coverage * 100, 0)}% coverage`]);
    }
    return facts;
  }
  if (block.kind === 'whatif') {
    const facts: Array<[string, string]> = [
      ['Outcome', block.outcome ?? 'Not recorded'],
      ['Scenario prediction', formatNumber(block.prediction)],
    ];
    if (block.lower !== null && block.upper !== null) {
      facts.push(['95% interval', `${formatNumber(block.lower)} to ${formatNumber(block.upper)}`]);
    }
    facts.push(['Baseline prediction', block.baselinePrediction === null ? 'Not available' : formatNumber(block.baselinePrediction)]);
    if (block.delta !== null) facts.push(['Change from baseline', signed(block.delta)]);
    return facts;
  }
  const goal =
    block.objective === 'target'
      ? `Reach ${block.target === null ? 'a target' : formatNumber(block.target)}`
      : block.objective === 'maximize'
        ? 'Maximise the prediction'
        : 'Minimise the prediction';
  const facts: Array<[string, string]> = [
    ['Goal', goal],
    ['Prediction at the recommended inputs', block.predicted === null ? 'Not available' : formatNumber(block.predicted)],
    ['Baseline prediction', block.baselinePredicted === null ? 'Not available' : formatNumber(block.baselinePredicted)],
  ];
  if (block.improvement !== null) facts.push(['Change from baseline', signed(block.improvement)]);
  facts.push(['Goal met', block.converged ? 'Yes' : 'No']);
  return facts;
}

/** The block's table: forecast rows, changed inputs, or recommended inputs. */
export function blockTable(block: ScenarioBlock): BlockTable {
  if (block.kind === 'forecast') {
    const banded = block.lower !== null && block.upper !== null;
    return {
      columns: banded ? ['Date', 'Forecast', 'Lower', 'Upper'] : ['Date', 'Forecast'],
      rows: block.dates.map((date, i) => {
        const row = [date, formatNumber(block.predictions[i])];
        if (banded) row.push(formatNumber(block.lower?.[i] ?? null), formatNumber(block.upper?.[i] ?? null));
        return row;
      }),
      note: block.rowsLeftOut > 0 ? `${block.rowsLeftOut} later forecast rows are not in this block.` : null,
    };
  }
  if (block.kind === 'whatif') {
    return {
      columns: ['Input', 'Baseline', 'Scenario'],
      rows: block.changes.map((change) => [change.name, change.baseline, change.value]),
      note: block.changesLeftOut > 0 ? `${block.changesLeftOut} more changed inputs are not in this block.` : null,
    };
  }
  return {
    columns: ['Input', 'Recommended', 'Searched range'],
    rows: block.inputs.map((input) => [input.name, input.value, input.range]),
    note: block.inputsLeftOut > 0 ? `${block.inputsLeftOut} more inputs are not in this block.` : null,
  };
}

/** Sentences under the block: what kind of number it is, and when it was taken. */
export function blockNotes(block: ScenarioBlock): string[] {
  const notes: string[] = [];
  if (block.kind === 'forecast' && block.heldLast) {
    notes.push('Scenario: each predictor is held at its last value for every future date. It is not a forecast of the predictors.');
  }
  if (block.kind === 'whatif') {
    notes.push('Inputs not listed are at the model\'s baseline values.');
  }
  if (block.kind === 'optimise') {
    notes.push(...block.warnings);
  }
  notes.push(capturedText(block));
  return notes;
}
