/**
 * Pure rules of the Optimise panel: which predictors start in the search,
 * the checks made on a finished search, and the Change column.
 */
import type { FeatureInfo, OptimizeDecisionBound } from '../../../api/whatif';
import type { OptimiseVarDraft } from '../../../store/scenarioSessionStore';

/**
 * A predictor's starting row. Nothing starts ticked: the analyst says which
 * inputs they can change. The training range still prefills Low and High.
 */
export function draftFromFeature(feature: FeatureInfo): OptimiseVarDraft {
  if (feature.type === 'categorical') {
    return {
      selected: false,
      low: '',
      high: '',
      levels: feature.categories ? [...feature.categories] : [],
    };
  }
  const available = feature.available !== false;
  const hasBounds = available && feature.min != null && feature.max != null;
  return {
    selected: false,
    low: hasBounds ? String(feature.min) : '',
    high: hasBounds ? String(feature.max) : '',
    levels: [],
  };
}

export interface OutcomeRange {
  min: number;
  max: number;
  /** Number of observed values the range comes from. */
  n: number;
}

interface OutcomeRow {
  actuals?: unknown;
  wflow_id?: string;
  group?: string;
}

/**
 * Smallest and largest observed outcome of one model's rows (one group's
 * when a group is named). Null when no row carries an observed value.
 */
export function observedOutcomeRange(
  rows: readonly OutcomeRow[],
  modelId?: string | null,
  group?: string | null,
): OutcomeRange | null {
  let min = Number.POSITIVE_INFINITY;
  let max = Number.NEGATIVE_INFINITY;
  let n = 0;
  for (const row of rows) {
    if (modelId && row.wflow_id !== modelId) continue;
    if (group && row.group !== group) continue;
    const value = row.actuals;
    if (typeof value !== 'number' || !Number.isFinite(value)) continue;
    if (value < min) min = value;
    if (value > max) max = value;
    n += 1;
  }
  return n > 0 ? { min, max, n } : null;
}

type Format = (value: number) => string;

/**
 * Warning for a prediction outside every outcome the model has seen, with
 * the numbers. Null when the prediction lies inside the range or the range
 * is unknown.
 */
export function outsideRangeWarning(
  predicted: number | null | undefined,
  range: OutcomeRange | null | undefined,
  outcome: string,
  format: Format,
): string | null {
  if (predicted == null || !Number.isFinite(predicted) || !range) return null;
  if (predicted >= range.min && predicted <= range.max) return null;
  const side = predicted > range.max ? 'above the largest' : 'below the smallest';
  return (
    `The predicted ${outcome} of ${format(predicted)} is ${side} value in the data ` +
    `(observed ${outcome} runs from ${format(range.min)} to ${format(range.max)}). ` +
    'The model has not seen an outcome like this, so treat the number as an extrapolation, not a result to plan on.'
  );
}

/** The searched numeric predictors whose best value is its Low or High bound. */
export function variablesOnBound(
  bestInputs: Record<string, unknown>,
  decisionVars: Record<string, OptimizeDecisionBound>,
): string[] {
  const names: string[] = [];
  for (const [name, spec] of Object.entries(decisionVars)) {
    if (spec.type === 'categorical' || spec.low == null || spec.high == null) continue;
    const best = bestInputs[name];
    if (typeof best !== 'number' || !Number.isFinite(best)) continue;
    const tolerance = 1e-9 * Math.max(1, Math.abs(spec.low), Math.abs(spec.high));
    if (Math.abs(best - spec.low) <= tolerance || Math.abs(best - spec.high) <= tolerance) {
      names.push(name);
    }
  }
  return names;
}

/** Number of searched predictors that have a Low and a High bound. */
export function boundedVariableCount(decisionVars: Record<string, OptimizeDecisionBound>): number {
  return Object.values(decisionVars).filter(
    (spec) => spec.type !== 'categorical' && spec.low != null && spec.high != null,
  ).length;
}

/**
 * Warning when more than half of the searched predictors ended on a bound:
 * the answer is then set by the bounds typed in, not found inside them.
 */
export function onBoundWarning(onBound: readonly string[], bounded: number): string | null {
  if (bounded === 0 || onBound.length * 2 <= bounded) return null;
  return (
    `${onBound.length} of the ${bounded} inputs searched ended on their Low or High bound ` +
    `(${onBound.join(', ')}). The answer is set by the bounds you entered, and this combination ` +
    'of values may never have occurred together. Narrow the bounds to values you could really set.'
  );
}

/** Best minus baseline for a numeric predictor; null when either is not a number. */
export function changeFromBaseline(best: unknown, baseline: unknown): number | null {
  if (typeof best !== 'number' || typeof baseline !== 'number') return null;
  if (!Number.isFinite(best) || !Number.isFinite(baseline)) return null;
  return best - baseline;
}
