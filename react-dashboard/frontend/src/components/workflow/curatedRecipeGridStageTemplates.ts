/**
 * curatedRecipeGridStageTemplates — the built-in "starter gallery" of curated
 * Recipe Grid stage templates.
 *
 * RecipeGridTemplateManager's header comment used to note "unlike
 * RecipeTemplateManager there are no curated presets for grids" — every stage
 * template was previously user-authored only (save/load via
 * GridStageTemplateManager + templateStore's `grid-stage` entries). This file
 * fills that gap with a fixed, read-only gallery of stages: one per curated
 * "recipe combo" category, each holding the category's known step types as
 * competing alternatives (+ a trailing skip). A user picks one from the "Add
 * stage from template" menu the same way they'd pick a saved stage — the
 * curated entries never touch localStorage and can't be renamed/deleted.
 *
 * Every `stepTypes` entry below is a real, already-registered catalog step
 * (see data/recipeSteps.ts) — this module deliberately carries NO hand-typed
 * params or column selectors of its own. `buildCuratedGridStage` resolves
 * defaults through `seedGridParams`/`columnsForStep`, the exact same catalog
 * helpers RecipeGridBuilder uses when a user adds a step by hand, so a
 * curated alternative can never drift out of sync with a step's real params
 * (see curatedRecipePresets.test.ts for the class of bug this avoids: a
 * hand-typed preset param that doesn't match the step's actual signature).
 *
 * One category from the source notes — "Column Selection" ("data
 * iterations") — has no discrete step type behind it; it's not represented
 * here (see the comment above CURATED_GRID_STAGE_TEMPLATES). Every
 * GridAlternative already carries its own `columns` selector per stage
 * (recipeGridTypes.ts), so iterating column subsets across alternatives is
 * already native to the grid builder and doesn't need a dedicated curated
 * stage of its own.
 */
import { getStepDefinition } from '../../data/recipeSteps';
import { genId } from '../../utils/genId';
import { columnsForStep, seedGridParams } from './gridAlternativeSeed';
import type { GridAlternative, GridStage } from './recipeGridTypes';

/** One curated category: a stage name/description + the step types it offers. */
export interface CuratedGridStageTemplate {
  /** Stable identifier (React key; not persisted, so it's fine to reorder). */
  id: string;
  /** Stage name — becomes the inserted GridStage's `name`. */
  name: string;
  /** Short human description shown as a tooltip in the "Add stage" menu. */
  description: string;
  /** Catalog step `type`s, each becoming one alternative (+ a trailing skip). */
  stepTypes: string[];
}

// Source: planning notes categorizing py_recipes steps into reusable "recipe
// combos". Every step type here was verified present in both
// py_recipes/recipe.py and data/recipeSteps.ts. Two omissions from the source
// notes, kept out deliberately rather than guessed at:
//   - Category "Column Selection" (no discrete step type — see file header).
//   - Time Series Features' "amount sign" sub-item — no matching step name
//     exists anywhere in py_recipes; likely a shorthand for something not
//     yet built, or a mis-transcription. Dropped rather than guessed.
export const CURATED_GRID_STAGE_TEMPLATES: CuratedGridStageTemplate[] = [
  {
    id: 'curated-imputation-ts',
    name: 'Imputation (Time Series)',
    description: 'Fill missing values with a rolling-window statistic or linear interpolation.',
    stepTypes: ['step_impute_roll', 'step_impute_linear'],
  },
  {
    id: 'curated-normalization',
    name: 'Normalization',
    description: 'Rescale numeric predictors: z-score, percentile rank, or a Yeo-Johnson-style best-fit normalizer.',
    stepTypes: ['step_normalize', 'step_percentile', 'step_best_normalize'],
  },
  {
    id: 'curated-encoding',
    name: 'Encoding',
    description: 'Turn categorical predictors into numeric features: one-hot, target-mean, or quantile encoding.',
    stepTypes: ['step_dummy', 'step_target_encode', 'step_quantile_encode'],
  },
  {
    id: 'curated-binning',
    name: 'Binning',
    description: 'Discretize a numeric predictor into bins, either evenly or via an optimal-split search.',
    stepTypes: ['step_discretize', 'step_optimal_bin'],
  },
  {
    id: 'curated-interaction',
    name: 'Interaction',
    description: 'Detect and add H-statistic-driven pairwise interaction features.',
    stepTypes: ['step_h_stat'],
  },
  {
    id: 'curated-splitwise',
    name: 'Splitwise',
    description: 'Tree-split-driven feature construction (splitwise partitioning / SAFE surrogate features).',
    stepTypes: ['step_splitwise', 'step_safe_v2'],
  },
  {
    id: 'curated-ts-features',
    name: 'Time Series Features',
    description:
      'Classic autoregressive/derived TS features: lag, diff, pct-change, rolling & EWM stats, decay weighting, regime detection, stationarity, deseasonalize, detrend, breakpoints, and auto-lag search.',
    stepTypes: [
      'step_lag',
      'step_diff',
      'step_pct_change',
      'step_rolling',
      'step_ewm',
      'step_best_lag',
      'step_weight_time_decay',
      'step_detect_regime',
      'step_stationary',
      'step_deseasonalize',
      'step_detrend',
      'step_breakpoint_dummies',
      'step_lag_auto',
    ],
  },
  {
    id: 'curated-initial-filtering',
    name: 'Initial Variable Filtering',
    description: 'Cheap, unsupervised first-pass filters: near-zero variance, correlation, VIF, and correlation clustering.',
    stepTypes: ['step_nzv', 'step_corr', 'step_vif', 'step_select_smart_corr', 'step_select_corr_cluster'],
  },
  {
    id: 'curated-initial-screening',
    name: 'Initial Variable Screening',
    description:
      'Supervised feature-screening methods (permutation, LOFO, model-based, sparse-group lasso, knockoffs, Granger causality, stationarity/cointegration/CV-stability screens, autocorrelation filtering) plus a trailing step to drop unselected predictors.',
    stepTypes: [
      'step_select_permutation',
      'step_select_lofo',
      'step_select_for_model',
      'step_select_sgl',
      'step_select_knockoff',
      'step_select_granger',
      'step_select_stationary',
      'step_select_cointegration',
      'step_select_ts_cv',
      'step_select_ts_stability',
      'step_select_autocorr_filter',
      'step_remove_original_predictors',
    ],
  },
  {
    id: 'curated-causal-screening',
    name: 'Causal Screening',
    description: 'Causal-discovery-based feature screening: PCMCI and VAR-LiNGAM.',
    stepTypes: ['step_select_pcmci', 'step_select_varlingam'],
  },
  {
    id: 'curated-fractional-differencing',
    name: 'Fractional Differencing',
    description: 'Fractionally difference a series for stationarity while preserving long memory; volatility-curve feature.',
    stepTypes: ['step_fractional_diff', 'step_volatility'],
  },
  {
    id: 'curated-anomalies',
    name: 'Anomalies',
    description: 'Clean or cap anomalous observations: model-based anomaly cleaning or winsorization.',
    stepTypes: ['step_clean_anomalies', 'step_winsorizer'],
  },
  {
    id: 'curated-genetic-selection',
    name: 'Genetic Algorithm Selection',
    description: 'Single/multi-objective (NSGA-II) genetic-algorithm feature selection.',
    stepTypes: ['step_select_genetic_algorithm'],
  },
];

/**
 * Resolve a curated template into a real GridStage, the same shape a
 * hand-built or saved-user stage produces. Each step type's alternative is
 * seeded via the catalog helpers (seedGridParams/columnsForStep) — never
 * hand-typed params — so a curated alternative always matches the step's
 * current real signature. Step types no longer present in the catalog are
 * skipped defensively rather than emitting a broken alternative; a stage with
 * zero remaining steps still gets its trailing skip so it never renders empty.
 */
export function buildCuratedGridStage(template: CuratedGridStageTemplate): GridStage {
  const alternatives: GridAlternative[] = template.stepTypes
    .filter((stepType) => getStepDefinition(stepType) != null)
    .map((stepType) => ({
      id: genId(),
      kind: 'step',
      stepType,
      columns: columnsForStep(stepType),
      params: seedGridParams(stepType),
    }));
  alternatives.push({ id: genId(), kind: 'skip', params: [] });
  return { id: genId(), name: template.name, alternatives };
}
