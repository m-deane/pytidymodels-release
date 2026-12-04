/**
 * Model and group selection for the Explain tab.
 *
 * One picker entry per model-stats row of the active run (a group's entry of a
 * grouped run is `model_id::group`), the same entries and labels as Model
 * Details' "Selected Model" picker, built from the same helpers. The chosen
 * entry is the one Model Details shows (`modelSelectionStore`), so moving
 * between the two tabs keeps the model and group.
 */

import { useCallback, useMemo } from 'react';

import { useGlobalFilters } from '../../hooks/useGlobalFilters';
import { selectedKeyFor, useModelSelectionStore } from '../../store/modelSelectionStore';
import type { CoefficientRow, WorkflowResult } from '../../types/modelResults';
import {
  isUngroupedLabel,
  modelFitKinds,
  modelSelectionKey,
  modelSelectionOptions,
  parseModelSelectionKey,
  selectModelCoefficients,
  type FitKind,
} from '../dashboard/modelDetailsHelpers';

export interface ExplainModel {
  /** Picker options (`model_id` or `model_id::group`). */
  options: Array<{ value: string; label: string }>;
  /** Key of the selected entry; '' when the run has no model. */
  selectedKey: string;
  setSelectedKey: (key: string) => void;
  modelId: string;
  group: string | undefined;
  /** Coefficient rows of the selected model/group. */
  coefficients: CoefficientRow[];
  fitKind: FitKind | undefined;
  /** Formula of the selected model, when the run stored one. */
  formula: string | undefined;
}

export function useExplainModel(activeResult: WorkflowResult | null): ExplainModel {
  const globalFilters = useGlobalFilters();
  const runId = activeResult?.jobId || activeResult?.id || '';
  const chosenKey = useModelSelectionStore((s) => selectedKeyFor(s, runId));
  const setChosenKey = useCallback(
    (key: string) => useModelSelectionStore.getState().setSelectedKey(runId, key),
    [runId],
  );

  const modelStats = useMemo(
    () => (activeResult ? globalFilters.filterStats(activeResult.modelStats) : []),
    [activeResult, globalFilters],
  );

  const isGroupedRun = useMemo(
    () => (activeResult?.modelStats ?? []).some((m) => !isUngroupedLabel(m.group)),
    [activeResult?.modelStats],
  );
  const fitKinds = useMemo(
    () => modelFitKinds(activeResult?.outputs ?? [], isGroupedRun),
    [activeResult?.outputs, isGroupedRun],
  );

  const options = useMemo(
    () => modelSelectionOptions(modelStats, isGroupedRun, fitKinds),
    [modelStats, isGroupedRun, fitKinds],
  );

  // The chosen entry while the run still has it, else the run's first entry.
  const selectedKey = options.some((o) => o.value === chosenKey)
    ? chosenKey
    : modelStats.length > 0
      ? modelSelectionKey(modelStats[0])
      : '';
  const { modelId, group } = parseModelSelectionKey(selectedKey);

  const coefficients = useMemo(() => {
    if (!activeResult || !modelId) return [];
    return selectModelCoefficients(activeResult.coefficients, modelId, group, isGroupedRun).rows;
  }, [activeResult, modelId, group, isGroupedRun]);

  return {
    options,
    selectedKey,
    setSelectedKey: setChosenKey,
    modelId,
    group,
    coefficients,
    fitKind: fitKinds.get(modelId),
    formula: (
      modelStats.find((m) => m.model_id === modelId && (group ? m.group === group : !m.group)) ??
      modelStats.find((m) => m.model_id === modelId)
    )?.formula,
  };
}
