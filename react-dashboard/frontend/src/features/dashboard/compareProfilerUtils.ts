/**
 * Shared-axis readings for the Compare-tab prediction profiler.
 * The plotted prediction at a slider index is the backend array entry at
 * that index. Nothing is interpolated or rescaled.
 */

export interface ProfilerModelRef {
  id: string;
  label: string;
}

export interface ProfilerCurvePoint {
  model_id: string;
  values: number[];
  predictions: number[];
  error?: string | null;
}

export interface ProfilerReadingRow {
  modelId: string;
  label: string;
  prediction: number | null;
  error: string | null;
}

export function profilerModelsFromSelection(
  models: { model_id: string; wflow_id?: string; model?: string }[],
  selectedIds: string[],
): ProfilerModelRef[] {
  const seen = new Set<string>();
  const chosen: ProfilerModelRef[] = [];
  for (const model of models) {
    if (!selectedIds.includes(model.model_id)) continue;
    if (!model.wflow_id || seen.has(model.wflow_id)) continue;
    seen.add(model.wflow_id);
    chosen.push({ id: model.wflow_id, label: model.model || model.model_id });
  }
  return chosen;
}

export function gridLength(curves: ProfilerCurvePoint[]): number {
  const grid = curves.find((curve) => curve.values.length > 0);
  return grid ? grid.values.length : 0;
}

export function readingAt(
  curves: ProfilerCurvePoint[],
  labels: Record<string, string>,
  index: number,
): { featureValue: number | null; rows: ProfilerReadingRow[] } {
  const grid = curves.find((curve) => curve.values.length > 0);
  const safeIndex = grid ? Math.min(Math.max(index, 0), grid.values.length - 1) : 0;
  const featureValue = grid ? grid.values[safeIndex] : null;
  return {
    featureValue,
    rows: curves.map((curve) => {
      const error = curve.error ? curve.error : null;
      const prediction =
        error || curve.predictions.length === 0
          ? null
          : curve.predictions[Math.min(safeIndex, curve.predictions.length - 1)];
      return {
        modelId: curve.model_id,
        label: labels[curve.model_id] || curve.model_id,
        prediction,
        error,
      };
    }),
  };
}
