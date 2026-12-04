/**
 * Recipes page state.
 *
 * The page has a workflow store of its own (`useRecipesPageStore`), handed to
 * the reused recipe components through `WorkflowStoreContext`. Recipes built
 * on the page live there and are kept across reloads under their own
 * localStorage key; the workflow builder's store is never written, except by
 * the explicit `sendRecipeToBuilder`.
 *
 * The dataset is the dashboard's: `followBuilderDataset` copies the builder's
 * files, column roles, detected frequency and models into the page store (one
 * way, builder to page) so the bake preview and step recommendations work on
 * the loaded dataset.
 */
import {
  createScopedWorkflowStore,
  useWorkflowStore,
  type RecipeConfig,
  type WorkflowState,
} from '../../store/workflowStore';

export const RECIPES_PAGE_STORAGE_KEY = 'recipes-page-storage';

export const useRecipesPageStore = createScopedWorkflowStore(RECIPES_PAGE_STORAGE_KEY);

function freshId(prefix: string, offset = 0): string {
  return `${prefix}-${Date.now() + offset}-${Math.random().toString(36).slice(2, 11)}`;
}

function withOutcome(formula: string, outcome: string): string {
  return formula.replace(/^\S+\s*~/, `${outcome} ~`);
}

function copyDataset(builder: WorkflowState, previous?: WorkflowState): void {
  const page = useRecipesPageStore.getState();
  const outcome = builder.dataConfig.outcomeColumn;
  // A new outcome column becomes the left-hand side of the page's formulas, as
  // it does for the builder's own recipes when a role is assigned.
  const outcomeChanged = outcome !== (previous?.dataConfig.outcomeColumn ?? page.dataConfig.outcomeColumn);
  useRecipesPageStore.setState({
    files: builder.files,
    dataConfig: builder.dataConfig,
    timeSeriesSplitConfig: builder.timeSeriesSplitConfig,
    models: builder.models,
    ...(outcome && outcomeChanged
      ? { recipes: page.recipes.map((r) => ({ ...r, formula: withOutcome(r.formula, outcome) })) }
      : {}),
  });
}

/**
 * Keep the page store's dataset in step with the builder's. Returns the
 * unsubscribe function.
 */
export function followBuilderDataset(): () => void {
  copyDataset(useWorkflowStore.getState());
  return useWorkflowStore.subscribe((state, previous) => {
    if (
      state.files === previous.files &&
      state.dataConfig === previous.dataConfig &&
      state.timeSeriesSplitConfig === previous.timeSeriesSplitConfig &&
      state.models === previous.models
    ) {
      return;
    }
    copyDataset(state, previous);
  });
}

/**
 * Add a copy of a page recipe to the workflow builder, with fresh ids so it
 * never collides with a builder recipe. When the builder has an outcome
 * column the copy's formula is put on it, like every other builder recipe.
 * Returns the recipe as added.
 */
export function sendRecipeToBuilder(recipe: RecipeConfig): RecipeConfig {
  const builder = useWorkflowStore.getState();
  const outcome = builder.dataConfig.outcomeColumn;
  const copy: RecipeConfig = {
    id: freshId('recipe'),
    name: recipe.name,
    formula: outcome ? withOutcome(recipe.formula, outcome) : recipe.formula,
    steps: (JSON.parse(JSON.stringify(recipe.steps)) as RecipeConfig['steps']).map((step, i) => ({
      ...step,
      id: freshId('step', i),
    })),
  };
  builder.addRecipe(copy);
  return copy;
}
