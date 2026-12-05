/**
 * Which fitted model, and which group of it, a scoring panel works against.
 *
 * Shared by the What-If, Optimise and Forecast tabs: all three work on the
 * live fitted model server-side, so they need the same list of models, the
 * same names for them, the same group list and the same link to the
 * dashboard's group filter. What-If and Optimise score a feature vector, so
 * their default is the best non-time-series model; Forecast can use any model
 * (`forecasting`), so its default is the best model outright. Each tab calls
 * the hook itself, so each keeps its own selection.
 */

import { useEffect, useMemo, useState } from 'react';

import { getEnsembleRunMode } from '../../../api/diagnostics';
import { useDashboardFilterStore } from '../../../store/dashboardFilterStore';
import {
  selectionKey,
  useScenarioSessionStore,
  type ScoringTab,
} from '../../../store/scenarioSessionStore';
import { useResultsStore } from '../../../store/resultsStore';
import type { WorkflowResult } from '../../../types/modelResults';

/** Model types that require temporal context — feature-vector scoring is not supported. */
export const TS_MODEL_TYPES: ReadonlySet<string> = new Set([
  'arima_reg', 'prophet_reg', 'exp_smoothing', 'arima_boost',
  'prophet_boost', 'lm_boost', 'stl_boost', 'ets_boost',
  'gam_boost', 'hybrid_model', 'tbats_reg', 'theta_reg',
  'croston_reg', 'stl_reg', 'neural_prophet_reg', 'varmax_reg',
  'seasonal_reg', 'sarimax_reg', 'naive_reg',
  'recursive_reg', 'window_reg',
]);

export interface ScoringContext {
  activeResult: WorkflowResult | null;
  /** Backend job of the active result; null with no run or an imported one. */
  workflowId: string | null;
  /** `wflow_id`s that can be scored (nested per-group models are excluded). */
  availableModels: string[];
  /** `wflow_id` → model type, for the time-series check. */
  wflowModelTypeMap: Record<string, string>;
  /** Best-ranked scoreable model (a non-time-series one when there is one). */
  bestModelId: string | undefined;
  selectedModelId: string | undefined;
  setSelectedModelId: (modelId: string | undefined) => void;
  isSelectedModelTS: boolean;
  allModelsAreTS: boolean;
  /** A non-time-series model to offer when a time-series one is selected. */
  bestNonTsModelId: string | null;
  /** Real groups of a nested/grouped fit (no whole-dataset sentinels). */
  availableGroups: string[];
  /** '' means every group pooled (never on a forecast or a per-group run). */
  selectedGroup: string;
  /** Select a group and mirror it into the dashboard's group filter. */
  setSelectedGroup: (group: string) => void;
  /**
   * True on the Forecast tab: a time-series model is as usable as any other,
   * and a grouped run is always forecast for one group (no pooled choice).
   */
  forecasting: boolean;
  /**
   * True when the run fitted one model per group (a nested run): it has no
   * pooled model, so a group is always chosen (no pooled choice), as on a
   * forecast. Read from the run's recorded fit mode.
   */
  perGroupFits: boolean;
}

export interface ScoringContextOptions {
  /** See `ScoringContext.forecasting`. Default false. */
  forecasting?: boolean;
}

/**
 * The best-ranked model among those a tab can use. Time-series models come
 * after every other model unless the tab forecasts, where rank alone decides.
 * `ranked` is best first; ids not in `available` are skipped.
 */
export function pickBestModelId(
  ranked: ReadonlyArray<{ wflow_id?: string; model?: string }>,
  available: readonly string[],
  modelTypes: Readonly<Record<string, string>>,
  forecasting: boolean,
): string | undefined {
  const usable = ranked.filter((m) => m.wflow_id && available.includes(m.wflow_id));
  if (!forecasting) {
    const nonTs = usable.find(
      (m) => !TS_MODEL_TYPES.has(modelTypes[m.wflow_id as string] ?? m.model ?? ''),
    );
    if (nonTs) return nonTs.wflow_id;
  }
  if (usable.length > 0) return usable[0].wflow_id;
  return available.length > 0 ? available[0] : undefined;
}

/**
 * The group a tab starts on when nothing was picked there: none (every group
 * pooled), or the first when the tab works on one group at a time (a forecast,
 * or a run fitted per group, which has no pooled model).
 */
export function initialGroup(
  kept: string | undefined,
  filterGroup: string | undefined,
  available: readonly string[],
  oneGroupAtATime: boolean,
): string {
  if (kept !== undefined && available.includes(kept)) return kept;
  if (kept === '' && !oneGroupAtATime) return '';
  if (filterGroup && available.includes(filterGroup)) return filterGroup;
  return oneGroupAtATime ? (available[0] ?? '') : '';
}

/**
 * @param tab  The tab the selection belongs to. When given, the model and
 *   group picked on that tab are kept per run in the scenario session store,
 *   so they are still selected after a visit to another tab. Each tab keeps
 *   its own; they are never shared.
 */
export function useScoringContext(
  tab?: ScoringTab,
  { forecasting = false }: ScoringContextOptions = {},
): ScoringContext {
  const { getActiveResult, getRankedModels } = useResultsStore();
  const activeResult = getActiveResult() ?? null;
  const workflowId = activeResult?.jobId ?? null;
  const keptSelection = useScenarioSessionStore((s) =>
    tab && workflowId ? s.selection[selectionKey(tab, workflowId)] : undefined,
  );
  const patchSelection = useScenarioSessionStore((s) => s.patchSelection);

  // Get available model IDs from results (wflow_id format matches backend pickle keys).
  // Exclude nested per-group models (contain '__') since scoring only supports
  // standard and global workflows.
  const availableModels = useMemo(() => {
    if (!activeResult) return [];
    const modelIds = new Set<string>();
    for (const stat of activeResult.stats) {
      if (stat.wflow_id && !stat.wflow_id.includes('__')) {
        modelIds.add(stat.wflow_id);
      }
    }
    return Array.from(modelIds);
  }, [activeResult]);

  // Map wflow_id → model type for TS detection
  const wflowModelTypeMap = useMemo(() => {
    const map: Record<string, string> = {};
    for (const stat of activeResult?.stats ?? []) {
      if (stat.wflow_id && stat.model) {
        map[stat.wflow_id] = stat.model;
      }
    }
    return map;
  }, [activeResult]);

  // MC8: Determine best-performing model (rank 1 on the shared rank score) to use as default.
  // Prefers non-TS models since feature-vector scoring doesn't work for time series.
  // Use wflow_id (not model_id) since backend pickle keys use wflow_id format.
  const bestModelId = useMemo(() => {
    if (!activeResult) return undefined;
    const ranked = getRankedModels(
      { workflows: [], groups: [], models: [], modelTypes: [], modelGroups: [], splits: [], years: [], months: [], selectedVariables: [], excludeVariables: [], variableFilterMode: 'ANY', includeContains: '', excludeContains: '' },
    );
    // Best non-TS model first, then best overall; rank alone on the Forecast tab.
    return pickBestModelId(ranked, availableModels, wflowModelTypeMap, forecasting);
  }, [activeResult, getRankedModels, availableModels, wflowModelTypeMap, forecasting]);

  // MC8: User-selectable model with best model as default
  // The Forecast tab starts on its model at once, so its panel does not first
  // ask the server about "no model" and then again about the best one.
  const [selectedModelId, setSelectedModelIdState] = useState<string | undefined>(
    keptSelection?.modelId ?? (forecasting ? bestModelId : undefined),
  );
  const setSelectedModelId = (modelId: string | undefined) => {
    setSelectedModelIdState(modelId);
    if (tab && workflowId) patchSelection(tab, workflowId, { modelId });
  };

  // Auto-set to best model when it becomes available
  useEffect(() => {
    if (bestModelId && !selectedModelId) {
      setSelectedModelIdState(bestModelId);
    }
  }, [bestModelId, selectedModelId]);

  // Detect if the selected model is a time series model (scoring not supported)
  const isSelectedModelTS = useMemo(() => {
    if (!selectedModelId) return false;
    const modelType = wflowModelTypeMap[selectedModelId];
    return modelType ? TS_MODEL_TYPES.has(modelType) : false;
  }, [selectedModelId, wflowModelTypeMap]);

  // True if every available model is a time series model
  const allModelsAreTS = useMemo(
    () => availableModels.length > 0 && availableModels.every((mid) => {
      const modelType = wflowModelTypeMap[mid];
      return modelType ? TS_MODEL_TYPES.has(modelType) : false;
    }),
    [availableModels, wflowModelTypeMap],
  );

  // Best non-TS alternative model to suggest when user picks a TS model
  const bestNonTsModelId = useMemo(() => {
    for (const mid of availableModels) {
      const modelType = wflowModelTypeMap[mid];
      if (modelType && !TS_MODEL_TYPES.has(modelType)) return mid;
    }
    return null;
  }, [availableModels, wflowModelTypeMap]);

  // Group context: derive available groups from result stats. E5: exclude the
  // whole-dataset sentinels ('all'/'overall'/'global'/'-'/'') so a standard or
  // global (non-panel) fit does NOT offer a spurious group selector — the group
  // control is meant only for genuine nested/grouped fits.
  const availableGroups = useMemo(() => {
    if (!activeResult) return [];
    const sentinels = new Set(['all', 'overall', 'global', '-', '']);
    const seen = new Set<string>();
    for (const stat of activeResult.stats) {
      const g = (stat as { group?: string }).group;
      if (g && !sentinels.has(g.trim().toLowerCase())) seen.add(g);
    }
    return Array.from(seen).sort();
  }, [activeResult]);

  // A nested run fitted one model per group: it has no pooled model to score.
  // The run's recorded fit mode decides (a global run has groups too).
  const [perGroupFits, setPerGroupFits] = useState(false);
  const hasGroups = availableGroups.length > 0;
  useEffect(() => {
    setPerGroupFits(false);
    if (!workflowId || !hasGroups || forecasting) return undefined;
    let cancelled = false;
    getEnsembleRunMode(workflowId)
      .then((mode) => {
        if (!cancelled) setPerGroupFits(mode.fit_mode === 'nested');
      })
      .catch(() => undefined);
    return () => {
      cancelled = true;
    };
  }, [workflowId, hasGroups, forecasting]);
  const oneGroupAtATime = forecasting || perGroupFits;

  // Seed selectedGroup from global filter store on first render / workflowId change
  const storeGroupFilter = useDashboardFilterStore((s) => s.groupFilter);
  const setGroupFilter = useDashboardFilterStore((s) => s.setGroupFilter);

  const [selectedGroup, setSelectedGroupState] = useState<string>(() =>
    forecasting
      ? initialGroup(keptSelection?.group, storeGroupFilter[0], availableGroups, true)
      : (keptSelection?.group ?? ''),
  );

  // Seed from store once on mount or when available groups change
  useEffect(() => {
    const storeGroup = storeGroupFilter[0];
    if (oneGroupAtATime) {
      setSelectedGroupState(initialGroup(keptSelection?.group, storeGroup, availableGroups, true));
      return;
    }
    // A group already picked on this tab for this run wins over the filter.
    if (keptSelection?.group !== undefined && availableGroups.includes(keptSelection.group)) {
      setSelectedGroupState(keptSelection.group);
    } else if (keptSelection?.group === '') {
      setSelectedGroupState('');
    } else if (storeGroup && availableGroups.includes(storeGroup)) {
      setSelectedGroupState(storeGroup);
    } else if (!availableGroups.includes(selectedGroup)) {
      setSelectedGroupState('');
    }
  // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [availableGroups, workflowId, oneGroupAtATime]);

  const setSelectedGroup = (group: string) => {
    setSelectedGroupState(group);
    if (tab && workflowId) patchSelection(tab, workflowId, { group });
    setGroupFilter(group ? [group] : []);
  };

  return {
    activeResult,
    workflowId,
    availableModels,
    wflowModelTypeMap,
    bestModelId,
    selectedModelId,
    setSelectedModelId,
    isSelectedModelTS,
    allModelsAreTS,
    bestNonTsModelId,
    availableGroups,
    selectedGroup,
    setSelectedGroup,
    forecasting,
    perGroupFits,
  };
}
