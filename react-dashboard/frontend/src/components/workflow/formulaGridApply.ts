/**
 * Formula Grid apply helpers — turn generated formulas into RecipeConfigs,
 * optionally cloning the screening recipe's steps onto every formula so the
 * second wave does not silently discard the first-wave pipeline.
 */
import { genId } from '../../utils/genId';
import type { RecipeConfig, RecipeShortlistProvenance, StepConfig } from '../../store/workflowStore';

function cloneValue<T>(value: T): T {
  try {
    return structuredClone(value);
  } catch {
    return JSON.parse(JSON.stringify(value)) as T;
  }
}

/** Deep-clone steps and mint a fresh id per step so N formula recipes never share keys. */
export function cloneRecipeSteps(steps: readonly StepConfig[]): StepConfig[] {
  return cloneValue([...steps]).map((step) => ({ ...step, id: genId() }));
}

/**
 * Pick the recipe whose steps should be copied onto the formula grid.
 * Prefers `preferredId` when that recipe has steps; otherwise the first
 * step-bearing recipe; otherwise null (formulas apply with empty steps).
 */
export function pickScreeningRecipe(
  recipes: readonly RecipeConfig[],
  preferredId?: string | null,
): RecipeConfig | null {
  if (preferredId) {
    const preferred = recipes.find((r) => r.id === preferredId);
    if (preferred && preferred.steps.length > 0) return preferred;
  }
  return recipes.find((r) => r.steps.length > 0) ?? null;
}

export function buildFormulaRecipes(
  formulas: readonly string[],
  sourceSteps: readonly StepConfig[] = [],
  sourceShortlist?: RecipeShortlistProvenance | null,
): RecipeConfig[] {
  return formulas.map((formula, i) => {
    const rhsSuffix = formula.split(' ~ ')[1]?.substring(0, 30) ?? formula.substring(0, 30);
    return {
      id: genId(),
      name: `Formula ${i + 1}: ${rhsSuffix}`,
      formula,
      steps: cloneRecipeSteps(sourceSteps),
      ...(sourceShortlist ? { sourceShortlist: { ...sourceShortlist } } : {}),
    };
  });
}
