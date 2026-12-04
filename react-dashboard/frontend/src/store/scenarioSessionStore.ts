/**
 * Scenario session store.
 *
 * Dashboard tabs unmount when they are left, so what the analyst did on
 * Forecast, What-If and Optimise lives here instead of in the tab: the last
 * forecast with its settings and files, the What-If values that differ from
 * the baseline, and the last optimisation with its setup. Each is kept per
 * run (job id), and What-If and Optimise also per model and group, since each
 * tab has its own selection. In memory only; a page reload starts empty.
 */
import { create } from 'zustand';
import type { ForecastResult } from '../types';
import type { OptimizeDecisionBound, OptimizeResponse } from '../api/whatif';

type Rows = Array<Record<string, unknown>>;

export interface ForecastSession {
  modelId: string | null;
  group: string | null;
  horizon: string;
  frequency: string;
  coverage: string;
  confMethod: string;
  keepData: boolean;
  arrangeIndex: boolean;
  newDataRows: Rows | null;
  newDataFileName: string | null;
  actualRows: Rows | null;
  actualFileName: string | null;
  /** Send each predictor's last value for every future date instead of a file. */
  holdLast: boolean;
  result: ForecastResult | null;
  /** True when `result` came from predictors held at their last value. */
  resultHeldLast: boolean;
  error: string | null;
}

export const DEFAULT_FORECAST_SESSION: ForecastSession = {
  modelId: null,
  group: null,
  horizon: '12',
  frequency: 'auto',
  coverage: '',
  confMethod: '',
  keepData: false,
  arrangeIndex: false,
  newDataRows: null,
  newDataFileName: null,
  actualRows: null,
  actualFileName: null,
  holdLast: false,
  result: null,
  resultHeldLast: false,
  error: null,
};

export interface OptimiseVarDraft {
  selected: boolean;
  low: string;
  high: string;
  levels: string[];
}

export interface OptimiseSession {
  /** Signature of the predictors the drafts were built for. */
  usableKey: string;
  drafts: Record<string, OptimiseVarDraft>;
  objective: 'maximize' | 'minimize' | 'target';
  target: string;
  constraintVar: string;
  constraintUb: string;
  integers: Record<string, boolean>;
  result: OptimizeResponse | null;
  /** The decision variables `result` was searched over. */
  resultVars: Record<string, OptimizeDecisionBound>;
}

export type ScoringTab = 'whatif' | 'optimise' | 'forecast';

export interface ScoringSelection {
  modelId?: string;
  group?: string;
}

export interface ScenarioSessionState {
  forecast: Record<string, ForecastSession>;
  /** Changed What-If values, keyed by `scoringKey`. */
  whatIf: Record<string, Record<string, unknown>>;
  optimise: Record<string, OptimiseSession>;
  /** Each tab's own model and group, keyed by `${tab}\u0000${jobId}`. */
  selection: Record<string, ScoringSelection>;
  patchForecast: (jobId: string, patch: Partial<ForecastSession>) => void;
  setWhatIfValue: (key: string, name: string, value: unknown) => void;
  clearWhatIfValue: (key: string, name: string) => void;
  clearWhatIf: (key: string) => void;
  saveOptimise: (key: string, session: OptimiseSession) => void;
  patchSelection: (tab: ScoringTab, jobId: string, patch: ScoringSelection) => void;
}

/** Key of one run's model and group ('' for none). */
export function scoringKey(jobId: string, modelId?: string | null, group?: string | null): string {
  return [jobId, modelId ?? '', group ?? ''].join('\u0000');
}

export function selectionKey(tab: ScoringTab, jobId: string): string {
  return `${tab}\u0000${jobId}`;
}

/**
 * The baseline values with the kept changes laid over them. A kept value for
 * a feature the model no longer has is dropped, never added.
 */
export function applyRetainedValues(
  defaults: Record<string, unknown>,
  retained: Record<string, unknown> | undefined,
): Record<string, unknown> {
  const values = { ...defaults };
  if (!retained) return values;
  for (const [name, value] of Object.entries(retained)) {
    if (name in defaults) values[name] = value;
  }
  return values;
}

export const useScenarioSessionStore = create<ScenarioSessionState>((set) => ({
  forecast: {},
  whatIf: {},
  optimise: {},
  selection: {},
  patchForecast: (jobId, patch) =>
    set((state) => ({
      forecast: {
        ...state.forecast,
        [jobId]: { ...(state.forecast[jobId] ?? DEFAULT_FORECAST_SESSION), ...patch },
      },
    })),
  setWhatIfValue: (key, name, value) =>
    set((state) => ({
      whatIf: { ...state.whatIf, [key]: { ...(state.whatIf[key] ?? {}), [name]: value } },
    })),
  clearWhatIfValue: (key, name) =>
    set((state) => {
      const kept = { ...(state.whatIf[key] ?? {}) };
      delete kept[name];
      return { whatIf: { ...state.whatIf, [key]: kept } };
    }),
  clearWhatIf: (key) =>
    set((state) => {
      const whatIf = { ...state.whatIf };
      delete whatIf[key];
      return { whatIf };
    }),
  saveOptimise: (key, session) =>
    set((state) => ({ optimise: { ...state.optimise, [key]: session } })),
  patchSelection: (tab, jobId, patch) =>
    set((state) => {
      const key = selectionKey(tab, jobId);
      return { selection: { ...state.selection, [key]: { ...(state.selection[key] ?? {}), ...patch } } };
    }),
}));

/** Empty the store (tests). */
export function resetScenarioSessions(): void {
  useScenarioSessionStore.setState({ forecast: {}, whatIf: {}, optimise: {}, selection: {} });
}
