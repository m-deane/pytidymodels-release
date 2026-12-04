/**
 * mapEngineStepConfig — translate a backend `recommend_recipe_steps` engine
 * recommendation into the `{ params?, columns? }` override shape that
 * `addStepAtStage` merges ON TOP of the catalog defaults.
 *
 * WHY a mapping layer is required: the engine emits param keys/value-shapes that
 * follow the PYTHON step signatures, while the React catalog
 * (`data/recipeSteps.ts`) defines its own LIBRARY param keys/types for the
 * Inspector UI. The two intentionally differ for some steps, so a one-click
 * "Add" of a recommendation must remap before merging or it would write keys the
 * Inspector cannot read (or values in the wrong unit). The known mismatches are
 * the closed set below; everything else passes through unchanged.
 *
 * KNOWN MISMATCHES (verified against data/recipeSteps.ts + CLAUDE.md API conv):
 *   • step_rolling  — engine `statistics: string[]`  → library `stats: string`
 *                     (KEY rename statistics→stats AND array→comma-joined value).
 *   • step_lag      — engine `lags: number[]`        → library `lags: string`
 *                     (key matches; VALUE array→comma-joined "1,7,14").
 *   • step_lead     — engine `leads: number[]`       → library `leads: string`
 *                     (key matches; VALUE array→comma-joined).
 *   • step_expanding/step_ewm — engine `statistics: string[]` → library
 *                     `statistics: string` (key matches; VALUE array→comma-join).
 *   • step_filter_missing — engine `threshold` is a FRACTION (0.2 == 20% missing);
 *                     the library param is a PERCENTAGE (0–100). Multiply ×100.
 *
 * Anything the engine sends for a step that the catalog does NOT declare as a
 * param key is DROPPED (so a stale/extra engine key can never pollute the step
 * params the Inspector renders). The `columns` field is converted from the
 * engine's comma-joined real-column string into the catalog `columns` shape
 * (selector token passed through; otherwise a string[] of explicit columns).
 */
import type { RecipeRecommendation } from '../../../api/recipes';
import { getStepDefinition } from '../../../data/recipeSteps';
import type { StepConfig } from '../../../store/workflowStore';

/** The override shape `addStepAtStage` accepts as its optional second argument. */
export interface EngineStepOverrides {
  params?: Record<string, unknown>;
  columns?: StepConfig['columns'];
}

/** The recognised catalog selector tokens (engine never emits these, but if a
 *  caller/back-end ever does, pass them through verbatim rather than treating
 *  them as a one-element column list). */
const SELECTOR_TOKENS = new Set<string>([
  'all_numeric',
  'all_numeric_predictors',
  'all_predictors',
  'all_nominal',
  'all_outcomes',
]);

/** Join an array engine value to the catalog's comma-joined string form; leave
 *  non-arrays as-is (already a scalar/string). */
function joinCsv(value: unknown): unknown {
  return Array.isArray(value) ? value.join(',') : value;
}

/**
 * Remap the engine param object onto the LIBRARY StepDefinition param keys for
 * `stepType`, dropping any key the catalog does not declare. Returns a NEW
 * object (never mutates the engine params). Returns `undefined` when no usable
 * params survive (so the override merge is a true no-op).
 */
function remapEngineParams(
  stepType: string,
  engineParams: Record<string, unknown>,
): Record<string, unknown> | undefined {
  const def = getStepDefinition(stepType);
  if (!def) return undefined;

  // The set of param keys the catalog (and therefore the Inspector) understands.
  const known = new Set(def.params.map((p) => p.name));

  // Per-step key/value transforms applied to a SHALLOW copy of the engine params
  // before the known-key filter runs.
  const src: Record<string, unknown> = { ...engineParams };

  // step_rolling: engine `statistics` (array) → library `stats` (comma-joined).
  // Guard against an engine that already supplies `stats` (don't clobber it).
  if (stepType === 'step_rolling' && 'statistics' in src && !('stats' in src)) {
    src['stats'] = joinCsv(src['statistics']);
    delete src['statistics'];
  }

  // step_lag / step_lead: engine arrays → library comma-joined strings (same key).
  if (stepType === 'step_lag' && Array.isArray(src['lags'])) {
    src['lags'] = joinCsv(src['lags']);
  }
  if (stepType === 'step_lead' && Array.isArray(src['leads'])) {
    src['leads'] = joinCsv(src['leads']);
  }

  // step_expanding / step_ewm: engine `statistics` array → library `statistics`
  // comma-joined string (same key, value shape differs).
  if (
    (stepType === 'step_expanding' || stepType === 'step_ewm') &&
    Array.isArray(src['statistics'])
  ) {
    src['statistics'] = joinCsv(src['statistics']);
  }

  // step_filter_missing: engine threshold is a FRACTION (0.2 == 20% missing);
  // the library param is a PERCENTAGE (0–100). Scale up so the Inspector renders
  // the intended value. Only touch numeric, in-fraction-range values.
  if (
    stepType === 'step_filter_missing' &&
    typeof src['threshold'] === 'number' &&
    (src['threshold'] as number) <= 1
  ) {
    src['threshold'] = (src['threshold'] as number) * 100;
  }

  // Keep only keys the catalog declares (drop unknown/stale engine keys safely).
  const mapped: Record<string, unknown> = {};
  for (const [key, value] of Object.entries(src)) {
    if (known.has(key) && value !== undefined && value !== null) {
      mapped[key] = value;
    }
  }
  return Object.keys(mapped).length > 0 ? mapped : undefined;
}

/**
 * Convert the engine's `columns` string into the catalog `StepConfig['columns']`
 * shape. The engine emits either a comma-joined list of REAL column names
 * (e.g. "sales, qty") or null. A selector token (should never come from the
 * engine, but tolerated) is passed through verbatim; otherwise the string is
 * split on commas (with optional surrounding whitespace) into an explicit list.
 * Returns `undefined` when there is nothing to override (so the catalog default
 * selector stands).
 */
function remapColumns(recColumns: string | null | undefined): StepConfig['columns'] | undefined {
  if (recColumns == null) return undefined;
  const trimmed = recColumns.trim();
  if (trimmed === '') return undefined;
  if (SELECTOR_TOKENS.has(trimmed)) {
    return trimmed as StepConfig['columns'];
  }
  const cols = trimmed
    .split(/,\s*/)
    .map((c) => c.trim())
    .filter((c) => c !== '');
  return cols.length > 0 ? cols : undefined;
}

/**
 * Build the `{ params?, columns? }` override object for a recommendation, or
 * `undefined` when the engine supplied neither usable params nor columns (so the
 * one-click add is identical to a plain catalog insert).
 */
export function mapEngineStepConfig(
  rec: RecipeRecommendation,
): EngineStepOverrides | undefined {
  const params =
    rec.params && Object.keys(rec.params).length > 0
      ? remapEngineParams(rec.step, rec.params)
      : undefined;
  const columns = remapColumns(rec.columns);

  if (params === undefined && columns === undefined) return undefined;
  const overrides: EngineStepOverrides = {};
  if (params !== undefined) overrides.params = params;
  if (columns !== undefined) overrides.columns = columns;
  return overrides;
}
