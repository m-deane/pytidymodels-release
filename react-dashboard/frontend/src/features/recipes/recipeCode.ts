/**
 * The Python for one recipe as a script: the imports the recipe needs, then
 * the recipe. Both parts come from the generator behind the builder's Code
 * pane, so the page and the builder write the same code for the same recipe.
 */
import type { RecipeConfig } from '../../store/workflowStore';
import { generateRecipe, generateRecipeImports } from '../../utils/codeGenerator';

export function recipeScript(
  recipe: RecipeConfig,
  context: { dateColumn?: string | null; groupColumn?: string | null } = {},
): string {
  const body = generateRecipe([recipe], {
    dateColumn: context.dateColumn ?? undefined,
    groupColumn: context.groupColumn ?? undefined,
  }).code;
  return `${generateRecipeImports([recipe]).join('\n')}\n\n${body}\n`;
}
