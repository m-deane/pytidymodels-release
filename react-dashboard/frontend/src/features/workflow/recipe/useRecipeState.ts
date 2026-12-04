/**
 * useRecipeState — the SHARED recipe-state hook the new RecipeStudio zones
 * consume (Phase 0).
 *
 * It reads the workflow store in scope (the app's useWorkflowStore unless a
 * page supplies its own through WorkflowStoreContext) and replicates the recipe logic that
 * lives inline in the classic RecipeManager (UnifiedWorkflowBuilder.tsx), so the
 * studio zones depend on this hook and the store ONLY — never on the 6k-line
 * monolith. The shapes here intentionally mirror RecipeManager's behaviour:
 *
 *   - `pipelinePlan` is the SAME stage-band render plan RecipeManager computes
 *     (getStepStage → contiguous bands, true array index preserved per step,
 *     empty canonical stages recorded for Expert-depth drop affordances).
 *   - `addStepAtStage` builds the new StepConfig exactly like RecipeManager's add
 *     path (column-selector default, default params, outcome auto-fill, the
 *     step_fourier period override) and then INSERTS it at the correct canonical
 *     stage slot (getStepStage + reorderStepsInRecipe) rather than appending.
 */
import { useCallback, useMemo, useState } from 'react';
import type { RecipeConfig, StepConfig } from '../../../store/workflowStore';
import {
  useScopedWorkflowStore,
  useScopedWorkflowStoreApi,
} from '../../../store/workflowStoreContext';
import { getStepDefinition, type StepDefinition } from '../../../data/recipeSteps';
import { fourierPeriodForFrequency, type FrequencyUnit } from '../../../utils/fourierPeriodDefault';
import {
  getStepOrderingHint,
  getStepStage,
  PIPELINE_STAGES,
  type PipelineStage,
} from '../../../utils/stepOrderingHints';
import { isLeakSensitiveStep } from './stepHelpers';
import type { SavedRecipeTemplate } from '../templateStore';

/** Mint a fresh recipe id (mirrors the classic handleCopyRecipe id formula). */
function freshRecipeId(): string {
  return `recipe-${Date.now()}-${Math.random().toString(36).slice(2, 11)}`;
}

/** Mint a fresh step id (mirrors the classic build-step / copy id formula). */
function freshStepId(offset = 0): string {
  return `step-${Date.now() + offset}-${Math.random().toString(36).slice(2, 11)}`;
}

type BandKey = PipelineStage | 'other';

interface BandItem {
  kind: 'band';
  bandKey: BandKey;
  count: number;
}

interface StepItem {
  kind: 'step';
  bandKey: BandKey;
  stepIndex: number;
  orderingHint: ReturnType<typeof getStepOrderingHint>;
}

type PlanItem = BandItem | StepItem;

export interface RecipePipelinePlan {
  items: PlanItem[];
  emptyStages: PipelineStage[];
}

// Canonical rank of each stage (its position in PIPELINE_STAGES). Steps with no
// canonical stage (getStepStage === null) sort after every ranked stage so a
// freshly-added "other" step lands at the end of the pipeline.
const STAGE_RANK: Record<PipelineStage, number> = PIPELINE_STAGES.reduce(
  (acc, stage, idx) => {
    acc[stage] = idx;
    return acc;
  },
  {} as Record<PipelineStage, number>,
);

function rankOf(stepType: string): number {
  const stage = getStepStage(stepType);
  return stage === null ? PIPELINE_STAGES.length : STAGE_RANK[stage];
}

/**
 * Optional overrides applied to a freshly-built step AFTER the catalog defaults.
 * Used by the "Recommend steps" one-click add to honour the engine's suggested
 * params (per-key) and columns. Both fields are merged ON TOP of the defaults so
 * a suggested value always wins, while any unset field keeps the catalog default
 * (e.g. the step_fourier period override below, or the outcome auto-fill).
 */
export interface AddStepOverrides {
  params?: Record<string, unknown>;
  columns?: StepConfig['columns'];
}

/**
 * Build a new StepConfig for `stepType` exactly like RecipeManager's add path:
 * the catalog column-selector default, default params, outcome auto-fill, and
 * the step_fourier period override derived from the detected frequency.
 *
 * When `overrides` are supplied (the recommendation one-click path), they are
 * merged AFTER all defaults: `overrides.params` spread over the default params
 * (per-key override; suggested values beat the step_fourier period override and
 * any catalog default), and `overrides.columns` replaces the default selector.
 */
function buildStep(
  stepDef: StepDefinition,
  outcomeColumn: string | null,
  autoDetectedUnit: FrequencyUnit,
  overrides?: AddStepOverrides,
): StepConfig {
  const defaultColumns: StepConfig['columns'] =
    stepDef.columnSelector === 'all_numeric'
      ? 'all_numeric'
      : stepDef.columnSelector === 'all_numeric_predictors'
        ? 'all_numeric_predictors'
        : stepDef.columnSelector === 'all_predictors'
          ? 'all_predictors'
          : stepDef.columnSelector === 'all_nominal'
            ? 'all_nominal'
            : [];

  const defaultParams: Record<string, unknown> = {};
  stepDef.params.forEach((p) => {
    if (p.default !== undefined) {
      defaultParams[p.name] = p.default;
    }
    if (p.name === 'outcome' && outcomeColumn) {
      defaultParams[p.name] = outcomeColumn;
    }
  });

  if (stepDef.type === 'step_fourier') {
    const derivedPeriod = fourierPeriodForFrequency(autoDetectedUnit);
    if (derivedPeriod !== undefined) {
      defaultParams['period'] = derivedPeriod;
    }
  }

  // Merge the recommendation overrides AFTER the defaults so suggested values
  // win per-key (params) and the suggested column selection replaces the
  // catalog default (columns) — while unspecified fields keep the default.
  const params = overrides?.params
    ? { ...defaultParams, ...overrides.params }
    : defaultParams;
  const columns = overrides?.columns !== undefined ? overrides.columns : defaultColumns;

  return {
    id: `step-${Date.now()}-${Math.random().toString(36).slice(2, 11)}`,
    type: stepDef.type,
    name: stepDef.name,
    category: stepDef.category,
    columns,
    params,
    enabled: true,
  };
}

export function useRecipeState() {
  const {
    recipes,
    addRecipe,
    updateRecipe,
    setRecipes,
    removeRecipe,
    addStepToRecipe,
    updateStepInRecipe,
    removeStepFromRecipe,
    reorderStepsInRecipe,
    dataConfig,
    setDataConfig,
    getAvailableColumns,
    timeSeriesSplitConfig,
  } = useScopedWorkflowStore();
  const workflowStore = useScopedWorkflowStoreApi();

  const [selectedRecipeId, setSelectedRecipeId] = useState<string | null>(
    recipes[0]?.id ?? null,
  );
  const [editingStepId, setEditingStepId] = useState<string | null>(null);

  // `recipes` can be replaced wholesale from outside this hook (wizard apply,
  // dataset-change reset, code-ledger apply — all mint fresh ids), which would
  // otherwise leave `selectedRecipeId` pointing at a recipe that no longer
  // exists: every store mutator below silently no-ops on an unknown id (the
  // Studio would look "stuck" with no error). Fall back to the first recipe
  // for THIS render so mutations never target a dangling id...
  const selectedRecipe = recipes.find((r) => r.id === selectedRecipeId) ?? recipes[0];
  const activeRecipeId = selectedRecipe?.id ?? null;
  const steps = selectedRecipe?.steps ?? [];

  // ...and re-point the stored selection on the next render so the exposed
  // `selectedRecipeId` (tab highlighting, etc.) stays consistent with what's
  // actually being edited instead of staying permanently stale.
  if (selectedRecipeId !== null && !recipes.some((r) => r.id === selectedRecipeId)) {
    setSelectedRecipeId(recipes[0]?.id ?? null);
  }

  // SAME stage-band plan computed in RecipeManager: walk the ordered steps and
  // start a new band each time the canonical stage changes; preserve the true
  // array index on every step item; record canonical stages that have no step.
  const pipelinePlan: RecipePipelinePlan = useMemo(() => {
    const planSteps = selectedRecipe?.steps ?? [];
    const stepTypes = planSteps.map((s) => s.type);
    const items: PlanItem[] = [];
    const presentStages = new Set<BandKey>();
    let currentBand: BandItem | null = null;
    planSteps.forEach((step, index) => {
      const bandKey: BandKey = getStepStage(step.type) ?? 'other';
      presentStages.add(bandKey);
      if (!currentBand || bandKey !== currentBand.bandKey) {
        currentBand = { kind: 'band', bandKey, count: 0 };
        items.push(currentBand);
      }
      currentBand.count += 1;
      items.push({
        kind: 'step',
        bandKey,
        stepIndex: index,
        orderingHint: getStepOrderingHint(index, stepTypes),
      });
    });
    const emptyStages = PIPELINE_STAGES.filter((stage) => !presentStages.has(stage));
    return { items, emptyStages };
  }, [selectedRecipe?.steps]);

  const outcomeColumn = dataConfig.outcomeColumn;
  const autoDetectedUnit = timeSeriesSplitConfig?.autoDetectedUnit;

  /**
   * Build the new step like RecipeManager's add path AND insert it at the
   * correct canonical stage slot. We append first (addStepToRecipe), then move
   * it (reorderStepsInRecipe) so it sits after the last step whose canonical
   * rank is <= the new step's rank — i.e. its natural pipeline position.
   *
   * `overrides` (optional) is the recommendation one-click path: the engine's
   * suggested params/columns merged ON TOP of the catalog defaults inside
   * buildStep. When omitted, the add behaves exactly as before (catalog
   * defaults only), so the plain Library StepCard add is unchanged.
   */
  const addStepAtStage = useCallback(
    (stepType: string, overrides?: AddStepOverrides): string | undefined => {
      if (!activeRecipeId) return undefined;
      const stepDef = getStepDefinition(stepType);
      if (!stepDef || stepDef.disabled) return undefined;

      const newStep = buildStep(stepDef, outcomeColumn ?? null, autoDetectedUnit, overrides);
      const recipe = workflowStore.getState().recipes.find((r) => r.id === activeRecipeId);
      const priorLen = recipe?.steps.length ?? 0;

      addStepToRecipe(activeRecipeId, newStep);

      // Compute the canonical target index against the prior (pre-append) steps.
      const newRank = rankOf(stepType);
      const priorSteps = recipe?.steps ?? [];
      let target = priorLen; // default: append (after every existing step)
      for (let i = 0; i < priorSteps.length; i++) {
        if (rankOf(priorSteps[i].type) > newRank) {
          target = i;
          break;
        }
      }
      const fromIndex = priorLen; // the appended step is last
      if (target !== fromIndex) {
        reorderStepsInRecipe(activeRecipeId, fromIndex, target);
      }
      return newStep.id;
    },
    [activeRecipeId, outcomeColumn, autoDetectedUnit, addStepToRecipe, reorderStepsInRecipe, workflowStore],
  );

  const reorderStep = useCallback(
    (from: number, to: number) => {
      if (!activeRecipeId) return;
      reorderStepsInRecipe(activeRecipeId, from, to);
    },
    [activeRecipeId, reorderStepsInRecipe],
  );

  const updateStep = useCallback(
    (stepId: string, patch: Partial<StepConfig>) => {
      if (!activeRecipeId) return;
      updateStepInRecipe(activeRecipeId, stepId, patch);
    },
    [activeRecipeId, updateStepInRecipe],
  );

  const removeStep = useCallback(
    (stepId: string) => {
      if (!activeRecipeId) return;
      removeStepFromRecipe(activeRecipeId, stepId);
    },
    [activeRecipeId, removeStepFromRecipe],
  );

  const toggleStep = useCallback(
    (stepId: string, enabled: boolean) => {
      if (!activeRecipeId) return;
      updateStepInRecipe(activeRecipeId, stepId, { enabled });
    },
    [activeRecipeId, updateStepInRecipe],
  );

  /**
   * Append a saved step group's steps into the ACTIVE recipe, each with a fresh
   * unique id. We reuse the SAME id formula `buildStep` mints
   * (`step-${Date.now()}-${random}`) so inserted steps can never collide with
   * existing recipe step ids, and we deep-clone columns/params so the saved
   * group is never mutated through a shared reference. Steps are APPENDED in
   * order (not stage-reordered) because the group is already an authored,
   * ordered sequence — reusing the single-step `addStepToRecipe` store mutator
   * in a loop (no new bulk mutator needed). `type/name/category/columns/params/
   * enabled` are carried over from each saved step unchanged.
   */
  const insertStepGroup = useCallback(
    (groupSteps: StepConfig[]) => {
      if (!activeRecipeId || groupSteps.length === 0) return;
      groupSteps.forEach((saved, offset) => {
        // Deep-clone columns/params so each inserted step is fully independent
        // of the saved group AND of its siblings (nested params arrays must not
        // be shared by reference).
        let copy: StepConfig;
        try {
          copy = structuredClone(saved);
        } catch {
          copy = JSON.parse(JSON.stringify(saved)) as StepConfig;
        }
        const cloned: StepConfig = {
          ...copy,
          // Mint a fresh unique id (the `+offset` keeps ids distinct even when
          // several steps in the same group land within one Date.now() tick).
          id: `step-${Date.now() + offset}-${Math.random().toString(36).slice(2, 11)}`,
        };
        addStepToRecipe(activeRecipeId, cloned);
      });
    },
    [activeRecipeId, addStepToRecipe],
  );

  // Add a fresh empty recipe and select it (mirrors the classic builder's add
  // path) — keeps the new recipe on the same outcome/formula as the current one.
  const addNewRecipe = useCallback(() => {
    const id = `recipe-${Date.now()}`;
    addRecipe({
      id,
      name: `Recipe ${recipes.length + 1}`,
      formula: selectedRecipe?.formula ?? 'outcome ~ .',
      steps: [],
    });
    setSelectedRecipeId(id);
  }, [addRecipe, recipes.length, selectedRecipe?.formula]);

  // Rename a recipe (mirrors the classic Recipe Name <Input> → updateRecipe path).
  const renameRecipe = useCallback(
    (id: string, name: string) => {
      updateRecipe(id, { name });
    },
    [updateRecipe],
  );

  // Rewrite the active recipe's formula (the single write path shared by the
  // target selector, the PredictorPicker, and the edit-as-code textarea).
  const updateFormula = useCallback(
    (formula: string) => {
      if (!activeRecipeId) return;
      updateRecipe(activeRecipeId, { formula });
    },
    [activeRecipeId, updateRecipe],
  );

  // Set the outcome/target column AND rewrite EVERY recipe's formula LHS to
  // the new target (outcomeColumn lives in the shared dataConfig, but each
  // recipe's formula string caches it on the left-hand side). Mirrors the
  // store's own `setColumnRole` handler (workflowStore.ts), which replaces
  // the LHS across `state.recipes.map(...)` -- rewriting only the active
  // recipe left every other recipe's formula pointing at the stale outcome.
  const setOutcome = useCallback(
    (column: string) => {
      setDataConfig({ outcomeColumn: column || null });
      if (column) {
        setRecipes(
          recipes.map((recipe) => ({
            ...recipe,
            formula: recipe.formula.replace(/^\S+\s*~/, `${column} ~`),
          })),
        );
      }
    },
    [setDataConfig, recipes, setRecipes],
  );

  // Deep-copy the active recipe (formula + ALL steps) with FRESH ids, name it
  // "<name> (Copy)", add via the store, and select the copy. Mirrors the classic
  // handleCopyRecipe verbatim (recipe-${ts}-${rand} / step-${ts}-${rand} ids).
  const duplicateRecipe = useCallback(
    (recipe: RecipeConfig) => {
      const copy: RecipeConfig = {
        id: freshRecipeId(),
        name: `${recipe.name} (Copy)`,
        formula: recipe.formula,
        steps: recipe.steps.map((step, offset) => ({
          ...step,
          id: freshStepId(offset),
        })),
      };
      addRecipe(copy);
      setSelectedRecipeId(copy.id);
    },
    [addRecipe],
  );

  // Remove a recipe and re-point the selection to a surviving recipe. Mirrors the
  // classic guard (only callable when >1 recipe) + re-select behaviour: the FIRST
  // recipe whose id differs becomes active (or null if none remain).
  const deleteRecipe = useCallback(
    (id: string) => {
      if (recipes.length <= 1) return;
      const survivor = recipes.find((r) => r.id !== id)?.id ?? null;
      removeRecipe(id);
      if (activeRecipeId === id) {
        setSelectedRecipeId(survivor);
      }
    },
    [recipes, removeRecipe, activeRecipeId],
  );

  // Load a SAVED RECIPE TEMPLATE as a NEW recipe (mirrors the classic
  // TemplateSelector load path at UnifiedWorkflowBuilder.tsx:1262-1272): build a
  // fresh-id RecipeConfig from the template's STEPS (each step gets a fresh id)
  // via the existing addRecipe, then select it. Adds a new recipe rather than
  // overwriting the active one — same as classic.
  //
  // FORMULA-AGNOSTIC: a saved template / curated preset is a reusable STEP
  // pipeline, so the new recipe inherits the CURRENT active recipe's formula
  // (which matches the loaded dataset) — NEVER the template's stored formula,
  // which would hard-code the source dataset's column names and break on a
  // different dataset. (Curated presets already behaved this way; this makes
  // user-saved templates match, so both are reusable across datasets.)
  const addRecipeFromTemplate = useCallback(
    (template: SavedRecipeTemplate) => {
      const recipe: RecipeConfig = {
        id: freshRecipeId(),
        name: template.name,
        formula: selectedRecipe?.formula ?? 'outcome ~ .',
        steps: template.steps.map((s, offset) => ({
          ...s,
          id: freshStepId(offset),
        })),
      };
      addRecipe(recipe);
      setSelectedRecipeId(recipe.id);
    },
    [addRecipe, selectedRecipe?.formula],
  );

  return {
    recipes,
    addNewRecipe,
    duplicateRecipe,
    deleteRecipe,
    renameRecipe,
    addRecipeFromTemplate,
    selectedRecipe,
    selectedRecipeId,
    setSelectedRecipeId,
    steps,
    pipelinePlan,
    addStepAtStage,
    insertStepGroup,
    reorderStep,
    updateStep,
    removeStep,
    toggleStep,
    updateFormula,
    setOutcome,
    editingStepId,
    setEditingStepId,
    isLeakSensitiveStep,
    getAvailableColumns,
    dataConfig,
  };
}

export type UseRecipeStateReturn = ReturnType<typeof useRecipeState>;
