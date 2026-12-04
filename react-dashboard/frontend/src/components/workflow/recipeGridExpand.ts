/**
 * recipeGridExpand
 * Pure, dependency-free cross-product engine for the Recipe Grid Builder.
 *
 * Mirrors the trivial cartesian product the library performs in
 * `generate_recipe_combinations` / `count_recipe_combinations`:
 *   - Each stage contributes a list of *options* (each option is a fully
 *     resolved step or a `null` skip).
 *   - An option list for a stage is the flat concat of every alternative's
 *     expansion; a multi-value param explodes one alternative into several
 *     options (one per param-combination).
 *   - The grid is the cartesian product of the per-stage option lists; each
 *     tuple, with its skips dropped, becomes one RecipeConfig with a POPULATED
 *     steps[] (the load-bearing divergence from the formula grid, which emits
 *     steps:[]).
 *
 * This module is deliberately import-light (only the catalog accessor + store
 * types) so the unit test can assert the same numbers as the python proving
 * test without rendering any React.
 */

import { getStepDefinition } from '../../data/recipeSteps';
import { genId } from '../../utils/genId';
import type { RecipeConfig, StepConfig } from '../../store/workflowStore';
import type {
  GridAlternative,
  GridParam,
  GridStage,
  ParamValue,
  RecipeGridSpec,
} from './recipeGridTypes';

// ============================================================
// Resolved step option (the materialised, params-baked step)
// ============================================================

export interface StepOption {
  stepType: string;
  columns: StepConfig['columns'];
  params: Record<string, ParamValue>;
}

/** A single stage option: a resolved step, or `null` for a skip (None). */
export type StageOption = StepOption | null;

// ============================================================
// Per-alternative param expansion
// ============================================================

/**
 * Cartesian product over each param's value-list for one *step* alternative.
 *   - mode='single' contributes a single-element list `[value]`.
 *   - mode='multi'  contributes its `values` (each one a grid dimension).
 * CSV `string` params keep their string values verbatim ("1,7"), so two CSV
 * strings become two distinct dimensions.
 *
 * Returns one param-map per combination. A step with no params (or all single)
 * yields exactly one param-map.
 */
export function paramCombos(alt: GridAlternative): Record<string, ParamValue>[] {
  // Build the per-param candidate-value lists in declared order.
  const perParam: { name: string; values: ParamValue[] }[] = alt.params.map((p: GridParam) => ({
    name: p.name,
    values: p.mode === 'multi' ? (p.values.length > 0 ? p.values : [p.value]) : [p.value],
  }));

  // Cartesian-product the candidate lists into concrete param-maps.
  let combos: Record<string, ParamValue>[] = [{}];
  for (const { name, values } of perParam) {
    const next: Record<string, ParamValue>[] = [];
    for (const partial of combos) {
      for (const v of values) {
        next.push({ ...partial, [name]: v });
      }
    }
    combos = next;
  }
  return combos;
}

/**
 * Number of param-combinations contributed by one alternative.
 *   skip → 1 (the single `null` option).
 *   step → product of each param's value-count (1 for single, values.length for
 *          multi). Multiple multi-params multiply (e.g. 2 × 2 = 4).
 */
export function paramComboCount(alt: GridAlternative): number {
  if (alt.kind === 'skip') return 1;
  return alt.params.reduce((product, p) => {
    const count = p.mode === 'multi' ? Math.max(1, p.values.length) : 1;
    return product * count;
  }, 1);
}

// ============================================================
// Per-stage option list
// ============================================================

/**
 * Flatten a stage into its concrete option list: concat each alternative's
 * expansion. A skip alternative yields the single `null` sentinel; a step
 * alternative yields one resolved StepOption per param-combination.
 */
export function stageOptions(stage: GridStage): StageOption[] {
  const options: StageOption[] = [];
  for (const alt of stage.alternatives) {
    if (alt.kind === 'skip' || !alt.stepType) {
      options.push(null);
      continue;
    }
    const stepType = alt.stepType;
    for (const params of paramCombos(alt)) {
      options.push({
        stepType,
        columns: alt.columns ?? 'all_numeric_predictors',
        params,
      });
    }
  }
  return options;
}

// ============================================================
// Count helper (the live badge)
// ============================================================

/**
 * Total number of recipes the grid will generate = product of per-stage option
 * counts. A stage's option count = sum over its alternatives of
 * paramComboCount(alt) (skip = +1, step = +its param-combination count). Stages
 * that contribute zero options are skipped from the product (guarded exactly
 * like FormulaGridBuilder.computeFormulaCount).
 */
export function computeRecipeGridCount(stages: GridStage[]): number {
  return stages.reduce((product, stage) => {
    const opts = stage.alternatives.reduce((sum, alt) => sum + paramComboCount(alt), 0);
    return opts > 0 ? product * opts : product;
  }, 1);
}

// ============================================================
// Grid-size guardrail
// ============================================================

/**
 * Default thresholds for the large-grid guardrail. A cartesian product can
 * explode silently (each multi-value param multiplies the recipe count, and
 * every recipe then fans out across the selected models), so the builder warns
 * and requires explicit acknowledgement before launching a very large run.
 * These are warn-only ceilings, NOT hard blocks — a legitimate large sweep is
 * still allowed once acknowledged.
 */
export const RECIPE_GRID_WARN_THRESHOLD = 200;
export const WORKFLOW_TOTAL_WARN_THRESHOLD = 500;

/**
 * A genuine, non-negotiable ceiling on the number of items a grid may
 * materialise — distinct from RECIPE_GRID_WARN_THRESHOLD above. The warn
 * threshold is soft (the user can tick "continue anyway" for a legitimately
 * large sweep); this one is not. A cartesian product with several multi-value
 * params can reach into the millions with just a few extra swept values, and
 * expandRecipeGrid() building that many RecipeConfig objects synchronously
 * would hang or crash the tab regardless of whether the user acknowledged a
 * warning. expandRecipeGrid() itself refuses to run past this (defense in
 * depth, in case a caller skips the UI-level guard), and the builder UI
 * disables Generate outright (no checkbox can override it) above this count.
 */
export const RECIPE_GRID_HARD_CAP = 20_000;

export interface GridSizeGuard {
  /** Number of items (recipes or formulas) the grid materialises. */
  itemCount: number;
  /** Model count the grid will fan out across (>=0; 0 ⇒ unknown / not yet chosen). */
  modelCount: number;
  /** itemCount × max(modelCount, 1) — the workflow-execution fan-out. */
  totalWorkflows: number;
  /** True when either ceiling is exceeded and acknowledgement should be required. */
  exceedsThreshold: boolean;
  /** True when itemCount exceeds RECIPE_GRID_HARD_CAP — an unconditional block, not a warn-and-continue. */
  exceedsHardCap: boolean;
  /** Which ceiling(s) tripped, for a precise user-facing message. */
  reasons: string[];
}

/** @deprecated kept as an alias so existing imports of RecipeGridGuard keep working. */
export type RecipeGridGuard = GridSizeGuard;

/**
 * Evaluate whether a grid (recipe grid OR formula grid — anything that
 * materialises N items and then crosses them with a model count) is "very
 * large" and should require explicit acknowledgement before launching.
 * `exceedsThreshold` is warn-only (never hard-blocks by itself); callers
 * should ALSO check `exceedsHardCap`, which is a genuine, non-negotiable
 * ceiling no acknowledgement should override (see RECIPE_GRID_HARD_CAP).
 * Pass the count of models the grid will cross with (0 if not yet chosen —
 * then only the item-count ceiling applies).
 *
 * `itemLabel` customises the user-facing reason text ("recipes" / "formulas").
 */
export function evaluateGridSizeGuard(
  itemCount: number,
  modelCount: number,
  itemLabel: string = 'recipes',
  itemWarnThreshold: number = RECIPE_GRID_WARN_THRESHOLD,
  workflowWarnThreshold: number = WORKFLOW_TOTAL_WARN_THRESHOLD,
): GridSizeGuard {
  const safeModelCount = Math.max(0, Math.floor(modelCount));
  const totalWorkflows = itemCount * Math.max(safeModelCount, 1);

  const reasons: string[] = [];
  if (itemCount > itemWarnThreshold) {
    reasons.push(`${itemCount} ${itemLabel} exceeds the ${itemWarnThreshold}-${itemLabel.replace(/s$/, '')} guideline`);
  }
  if (safeModelCount > 0 && totalWorkflows > workflowWarnThreshold) {
    reasons.push(
      `${itemCount} ${itemLabel} × ${safeModelCount} models = ${totalWorkflows} workflows ` +
        `exceeds the ${workflowWarnThreshold}-workflow guideline`,
    );
  }
  if (itemCount > RECIPE_GRID_HARD_CAP) {
    reasons.push(
      `${itemCount} ${itemLabel} exceeds the hard ${RECIPE_GRID_HARD_CAP.toLocaleString()}-${itemLabel.replace(/s$/, '')} limit — reduce the grid before continuing`,
    );
  }

  return {
    itemCount,
    modelCount: safeModelCount,
    totalWorkflows,
    exceedsThreshold: reasons.length > 0,
    exceedsHardCap: itemCount > RECIPE_GRID_HARD_CAP,
    reasons,
  };
}

/**
 * Recipe-grid-specific convenience wrapper: computes the recipe count from
 * `stages` and delegates to the generic evaluateGridSizeGuard. Kept for the
 * many existing call sites (RecipeGridBuilder, RecipeGridPreview) so they
 * don't need to call computeRecipeGridCount themselves. Also exposes
 * `recipeCount` (= `.itemCount`) for backwards-compatible destructuring.
 */
export function evaluateRecipeGridGuard(
  stages: GridStage[],
  modelCount: number,
  recipeWarnThreshold: number = RECIPE_GRID_WARN_THRESHOLD,
  workflowWarnThreshold: number = WORKFLOW_TOTAL_WARN_THRESHOLD,
): GridSizeGuard & { recipeCount: number } {
  const recipeCount = computeRecipeGridCount(stages);
  const guard = evaluateGridSizeGuard(
    recipeCount,
    modelCount,
    'recipes',
    recipeWarnThreshold,
    workflowWarnThreshold,
  );
  return { ...guard, recipeCount };
}

// ============================================================
// Tuple → RecipeConfig
// ============================================================

/**
 * Port of useRecipeState.ts `buildStep`, but taking already-resolved params
 * (from the cross-product) instead of catalog defaults. Produces a populated
 * StepConfig — the entire point of the recipe grid versus the formula grid.
 */
export function buildGridStep(option: StepOption): StepConfig {
  const stepDef = getStepDefinition(option.stepType);
  // Drop empty-string params. seedGridParams has no dataset/outcome context
  // (it seeds from the catalog alone), so a required string param like
  // 'outcome' can only default to ''. Sending `outcome: ''` verbatim wins
  // over the backend's own auto-inject fallback
  // (`step_params.get('outcome', outcome_col)` returns '' because the key IS
  // present) — dropping the key entirely lets that fallback resolve the real
  // workflow outcome instead. Matches labelForOption's existing convention of
  // treating '' as "unset" for these grid-seeded params.
  const params = Object.fromEntries(
    Object.entries(option.params).filter(([, v]) => v !== '')
  );
  return {
    id: genId(),
    type: option.stepType,
    name: stepDef?.name ?? option.stepType,
    category: stepDef?.category ?? 'Other',
    columns: option.columns,
    params,
    enabled: true,
  };
}

/**
 * Short, human label for one resolved step option, including any multi-param
 * values so distinct param-bearing recipes are visually distinguishable, e.g.
 * `scale·normalize` or `reduce·pca(num_comp=5)`.
 */
function labelForOption(stageName: string, option: StepOption): string {
  const stepDef = getStepDefinition(option.stepType);
  // Short step name: drop the `step_` prefix for readability.
  const shortName = option.stepType.replace(/^step_/, '');
  const base = `${stageName}·${stepDef?.name ?? shortName}`;
  const paramBits = Object.entries(option.params)
    .filter(([, v]) => v !== undefined && v !== null && v !== '')
    .map(([k, v]) => `${k}=${v}`);
  return paramBits.length > 0 ? `${base}(${paramBits.join(', ')})` : base;
}

// ============================================================
// Full expansion
// ============================================================

/**
 * Materialise the grid: cartesian-product the per-stage option lists (in stage
 * order), drop skip (`null`) entries, build a populated StepConfig per surviving
 * option, and assemble a RecipeConfig per tuple carrying the spec's formula.
 *
 * An all-skip tuple yields a valid base RecipeConfig with zero steps.
 *
 * Throws if the grid would materialise more than RECIPE_GRID_HARD_CAP
 * recipes. This is deliberate defense-in-depth: the UI-level guard
 * (evaluateGridSizeGuard) is meant to stop the user from reaching this call
 * at all above the hard cap, but a few multi-value params can put the
 * cartesian product in the millions, and actually building that many
 * RecipeConfig objects synchronously would hang or crash the tab regardless
 * of how it was reached.
 */
export function expandRecipeGrid(spec: RecipeGridSpec): RecipeConfig[] {
  const projectedCount = computeRecipeGridCount(spec.stages);
  if (projectedCount > RECIPE_GRID_HARD_CAP) {
    throw new Error(
      `Recipe grid would materialise ${projectedCount} recipes, exceeding the ` +
        `hard limit of ${RECIPE_GRID_HARD_CAP.toLocaleString()}. Reduce the number of stages, ` +
        `alternatives, or swept parameter values before generating.`,
    );
  }

  // Per-stage option lists, dropping stages that contribute nothing (matches
  // computeRecipeGridCount's guard so count and materialisation never diverge).
  const optionLists = spec.stages
    .map((stage) => ({ stage, options: stageOptions(stage) }))
    .filter((entry) => entry.options.length > 0);

  // Cartesian product over the option lists, retaining the owning stage so the
  // name builder can prefix each option with its stage label.
  type TupleEntry = { stageName: string; option: StageOption };
  let tuples: TupleEntry[][] = [[]];
  for (const { stage, options } of optionLists) {
    const next: TupleEntry[][] = [];
    for (const partial of tuples) {
      for (const option of options) {
        next.push([...partial, { stageName: stage.name, option }]);
      }
    }
    tuples = next;
  }

  return tuples.map((tuple, i) => {
    const activeOptions = tuple.filter(
      (entry): entry is { stageName: string; option: StepOption } => entry.option !== null,
    );

    const steps: StepConfig[] = activeOptions.map((entry) => buildGridStep(entry.option));

    const labelParts = activeOptions.map((entry) => labelForOption(entry.stageName, entry.option));
    const name =
      labelParts.length > 0
        ? `Recipe ${i + 1}: ${labelParts.join(' › ')}`
        : `Recipe ${i + 1}: base (no steps)`;

    return {
      id: genId(),
      name,
      formula: spec.formula,
      steps,
    };
  });
}
