/**
 * curatedRecipePresets — the single source of truth for the curated, step-only
 * recipe presets surfaced in the Recipe Studio "Load recipe template" menu.
 *
 * These were historically inlined in UnifiedWorkflowBuilder.tsx (the classic
 * RecipeManager's `RECIPE_TEMPLATE_PRESETS` local fallback). When the classic
 * builder was removed, the presets were lifted here so the studio owns them
 * directly with no dependency on the 6k-line monolith.
 *
 * A curated preset is STEP-ONLY (no formula): it defines an ordered list of
 * recipe steps, each with a `columns` string-selector (NOT the backend dict
 * shape — see `normalizeCuratedTemplate` for the wire shape) and `params`. The
 * `curatedToSavedTemplate` adapter turns a preset into the `SavedRecipeTemplate`
 * shape `addRecipeFromTemplate` consumes (formula carried from the active
 * recipe, fresh ids minted at apply time by the hook).
 *
 * Param names follow the verified API conventions in CLAUDE.md: step_lag uses
 * `lags` (List[int]); step_rolling uses `stats` (List[str]); the TS-feature
 * steps lag the TARGET so they set `columns: 'all_numeric'` (multivariate-safe
 * per the selector policy), while normalize/dummy stay on the leak-safe
 * `all_numeric_predictors` default.
 */
import type { StepConfig } from '../../../store/workflowStore';
import { getStepDefinition } from '../../../data/recipeSteps';
import type { SavedRecipeTemplate } from '../templateStore';

/** A single step entry inside a curated preset (column-selector union). */
export interface CuratedPresetStep {
  type: string;
  params: Record<string, unknown>;
  /**
   * Column selector. A string is one of the named selectors
   * (`all_numeric` / `all_numeric_predictors` / …); a `string[]` is an explicit
   * column list (the backend `{type:'specific',columns:[...]}` shape).
   */
  columns?: string | string[];
}

/** A curated, step-only recipe preset (no formula — see adapter). */
export interface CuratedRecipePreset {
  /** Stable identifier (also the menu key). */
  value: string;
  /** Human-readable menu label. */
  label: string;
  /** Ordered steps to drop into the active recipe. */
  steps: CuratedPresetStep[];
}

// F-BL-10: one preset per detected data shape (baseline / time-series /
// grouped-panel / feature-selection / ML-tabular). Verbatim port of the classic
// RECIPE_TEMPLATE_PRESETS so the studio keeps full parity with the old chips.
export const CURATED_RECIPE_PRESETS: CuratedRecipePreset[] = [
  {
    label: 'Baseline (normalize only)',
    value: 'baseline_normalize',
    steps: [{ type: 'step_normalize', params: {}, columns: 'all_numeric_predictors' }],
  },
  {
    label: 'Time Series Baseline',
    value: 'ts_baseline',
    steps: [
      { type: 'step_lag', params: { lags: [1, 3] }, columns: 'all_numeric' },
      { type: 'step_normalize', params: {}, columns: 'all_numeric_predictors' },
    ],
  },
  {
    label: 'Feature Selection Pipeline',
    value: 'feat_selection',
    steps: [
      { type: 'step_lag', params: { lags: [1, 12] }, columns: 'all_numeric' },
      { type: 'step_normalize', params: {}, columns: 'all_numeric_predictors' },
      { type: 'step_select_shap', params: { top_n: 10 }, columns: 'all_predictors' },
    ],
  },
  {
    label: 'Full TS Pipeline',
    value: 'full_ts',
    steps: [
      { type: 'step_lag', params: { lags: [1, 7] }, columns: 'all_numeric' },
      {
        type: 'step_rolling',
        params: { window: 7, stats: ['mean'], closed: 'left' },
        columns: 'all_numeric',
      },
      { type: 'step_fourier', params: { period: 365, K: 3 } },
      { type: 'step_normalize', params: {}, columns: 'all_numeric_predictors' },
      { type: 'step_naomit', params: {}, columns: 'all_predictors' },
    ],
  },
  {
    label: 'Grouped / Panel Baseline',
    value: 'panel_baseline',
    steps: [
      { type: 'step_lag', params: { lags: [1] }, columns: 'all_numeric' },
      { type: 'step_normalize', params: {}, columns: 'all_numeric_predictors' },
      { type: 'step_naomit', params: {}, columns: 'all_predictors' },
    ],
  },
  {
    label: 'ML Tabular (impute + dummy + normalize)',
    value: 'ml_tabular',
    steps: [
      { type: 'step_impute_median', params: {}, columns: 'all_numeric_predictors' },
      { type: 'step_dummy', params: {}, columns: 'all_nominal' },
      { type: 'step_normalize', params: {}, columns: 'all_numeric_predictors' },
    ],
  },
];

/**
 * Resolve the column-selector for a preset step exactly like the classic
 * applyTemplate fallback (UnifiedWorkflowBuilder.tsx applyTemplate): the
 * preset's explicit string wins; otherwise fall back to the catalog
 * columnSelector default; otherwise an empty (custom) selection.
 */
function resolveColumns(step: CuratedPresetStep): StepConfig['columns'] {
  if (step.columns !== undefined) return step.columns as StepConfig['columns'];
  const def = getStepDefinition(step.type);
  switch (def?.columnSelector) {
    case 'all_numeric':
      return 'all_numeric';
    case 'all_numeric_predictors':
      return 'all_numeric_predictors';
    case 'all_predictors':
      return 'all_predictors';
    case 'all_nominal':
      return 'all_nominal';
    default:
      return [];
  }
}

/**
 * Adapt a curated preset into the `SavedRecipeTemplate` shape that
 * `addRecipeFromTemplate` accepts unchanged. Each step is materialised into a
 * full StepConfig (name/category resolved from the catalog, columns resolved via
 * the classic fallback). Step ids are left empty — `addRecipeFromTemplate` mints
 * fresh ids per step via `freshStepId(offset)`.
 *
 * Curated presets are STEP-ONLY and FORMULA-AGNOSTIC: the result carries an
 * empty formula, and `addRecipeFromTemplate` ignores it — loading a preset (just
 * like loading a user-saved template) inherits the CURRENT active recipe's
 * formula, so the same pipeline is reusable across datasets without clobbering
 * the outcome/predictor formula.
 */
export function curatedToSavedTemplate(
  preset: CuratedRecipePreset,
): SavedRecipeTemplate {
  return {
    id: `preset-${preset.value}`,
    name: preset.label,
    savedAt: new Date().toISOString(),
    formula: '',
    steps: preset.steps.map((s) => {
      const def = getStepDefinition(s.type);
      return {
        id: '',
        type: s.type,
        name: def?.name ?? s.type,
        category: def?.category ?? 'Unknown',
        columns: resolveColumns(s),
        params: s.params ?? {},
        enabled: true,
      } satisfies StepConfig;
    }),
  };
}

/**
 * The backend GET /api/recipes/templates wire shape: `columns` is a DICT
 * (`{type:'all_numeric_predictors'}` / `{type:'all_outcomes'}` /
 * `{type:'specific',columns:[...]}`) and there is NO formula. This is the raw
 * RecipeTemplate Pydantic payload.
 */
export interface BackendCuratedTemplate {
  id?: string;
  value?: string;
  name?: string;
  label?: string;
  steps?: Array<{
    type: string;
    columns?: { type?: string; columns?: string[] } | string;
    params?: Record<string, unknown>;
  }>;
}

/**
 * Normalize a backend curated template into the local `CuratedRecipePreset`
 * shape: map the dict `columns` selector onto the StepConfig string union
 * (`{type:'specific',columns:[...]}` → the cols array; any other
 * `{type:'<selector>'}` → the `.type` string). The backend has no formula, so
 * the result stays step-only (formula inherited at apply time).
 */
export function normalizeCuratedTemplate(
  backend: BackendCuratedTemplate,
): CuratedRecipePreset {
  return {
    value: backend.value || backend.id || '',
    label: backend.label || backend.name || '',
    steps: (backend.steps ?? []).map((s) => {
      let columns: string | string[] | undefined;
      const c = s.columns;
      if (typeof c === 'string') {
        columns = c;
      } else if (c && typeof c === 'object') {
        if (c.type === 'specific' && Array.isArray(c.columns)) {
          // Explicit column list — pass the array through verbatim (the
          // StepConfig.columns union allows a string[] for named columns).
          columns = c.columns;
        } else if (c.type) {
          // A named selector ({type:'all_outcomes'} / {type:'all_numeric…'}) —
          // its `.type` IS the string-selector value.
          columns = c.type;
        }
      }
      const step: CuratedPresetStep = { type: s.type, params: s.params ?? {} };
      if (columns !== undefined) step.columns = columns;
      return step;
    }),
  };
}
