/**
 * Recipes page: build recipes, recipe grids and templates outside a workflow.
 *
 * It mounts the builder's own components (RecipeStudio, RecipeGridBuilder and
 * the template managers inside them) on a workflow store of its own, so
 * nothing done here changes the workflow builder's recipes. Templates are the
 * exception by design: they are saved to the shared template store, so a
 * template saved here is in the builder's menus and the reverse. "Use in
 * builder" copies the selected recipe into the workflow builder.
 *
 * Building, templates, grid expansion and code need no dataset. The bake
 * preview and step recommendations use the dataset loaded on the Data tab.
 */
import { useCallback, useEffect, useRef, useState } from 'react';
import { ArrowRight, Database } from 'lucide-react';
import { RecipeGridBuilder } from '../../components/workflow/RecipeGridBuilder';
import { useNavigationStore } from '../../store/navigationStore';
import { WorkflowStoreContext } from '../../store/workflowStoreContext';
import { RecipeStudio } from '../workflow/recipe/RecipeStudio';
import { TemplateTransfer } from '../workflow/TemplateTransfer';
import { TEMPLATES_CHANGED_EVENT } from '../workflow/templateStore';
import {
  TRANSFER_KINDS,
  TRANSFER_KIND_LABELS,
  getTransferTemplates,
  type TransferKind,
} from '../workflow/templateTransfer';
import { RecipeCodePane } from './RecipeCodePane';
import { followBuilderDataset, sendRecipeToBuilder, useRecipesPageStore } from './recipesPageStore';

const CARD_CLASS =
  'min-w-0 rounded-xl border border-[var(--border-primary)] bg-[var(--bg-secondary)] p-4 shadow-sm sm:p-5';
const HEADING_CLASS = 'text-sm font-semibold text-[var(--text-primary)]';
const NOTE_CLASS = 'mt-1 text-xs text-[var(--text-muted)]';
const BUTTON_CLASS =
  'shell-hit inline-flex items-center gap-1.5 rounded-md border border-[var(--border-primary)] bg-[var(--bg-primary)] px-2.5 py-1.5 text-xs font-medium text-[var(--text-primary)] hover:bg-[var(--bg-hover)] focus:outline-none focus-visible:ring-2 focus-visible:ring-[var(--ring)] disabled:cursor-not-allowed disabled:opacity-50';
const PRIMARY_BUTTON_CLASS =
  'shell-hit inline-flex items-center gap-1.5 rounded-md bg-[var(--primary)] px-3 py-1.5 text-xs font-semibold text-[var(--on-primary)] hover:opacity-90 focus:outline-none focus-visible:ring-2 focus-visible:ring-[var(--ring)] disabled:cursor-not-allowed disabled:opacity-50';

function countTemplates(): Record<TransferKind, number> {
  const counts: Record<TransferKind, number> = {
    recipe: 0,
    'step-group': 0,
    grid: 0,
    'grid-stage': 0,
  };
  for (const template of getTransferTemplates()) counts[template.type] += 1;
  return counts;
}

export default function RecipesPage(): React.JSX.Element {
  // The dataset (files, roles, frequency) is the dashboard's; recipes are the page's.
  useEffect(() => followBuilderDataset(), []);

  const recipes = useRecipesPageStore((s) => s.recipes);
  const fileId = useRecipesPageStore((s) => s.dataConfig.selectedFileId);
  const fileName = useRecipesPageStore(
    (s) => s.files.find((f) => f.id === s.dataConfig.selectedFileId)?.name ?? null,
  );
  const outcomeColumn = useRecipesPageStore((s) => s.dataConfig.outcomeColumn);
  const dateColumn = useRecipesPageStore((s) => s.dataConfig.dateColumn);
  const groupColumn = useRecipesPageStore((s) => s.dataConfig.groupColumn);
  const navigateToWorkflow = useNavigationStore((s) => s.navigateToWorkflow);

  const [activeRecipeId, setActiveRecipeId] = useState<string | null>(null);
  const activeRecipe = recipes.find((r) => r.id === activeRecipeId) ?? recipes[0];

  const [sent, setSent] = useState<string | null>(null);
  const useInBuilder = (): void => {
    if (!activeRecipe) return;
    const added = sendRecipeToBuilder(activeRecipe);
    setSent(
      `Added "${added.name}" (${added.steps.length} ${
        added.steps.length === 1 ? 'step' : 'steps'
      }) to the workflow builder as a new recipe.`,
    );
  };

  // Recipe grid: "Add recipes" appends the expanded recipes to this page's
  // recipes, then the studio is brought back into view.
  const studioRef = useRef<HTMLElement>(null);
  const [gridNote, setGridNote] = useState<string | null>(null);
  const recipeCountRef = useRef(recipes.length);
  const onGridApplied = useCallback(() => {
    const total = useRecipesPageStore.getState().recipes.length;
    const before = recipeCountRef.current;
    setGridNote(
      total > before
        ? `Added ${total - before} ${total - before === 1 ? 'recipe' : 'recipes'} to the recipe builder above.`
        : `The recipe builder above now holds the ${total} grid ${total === 1 ? 'recipe' : 'recipes'}.`,
    );
    studioRef.current?.scrollIntoView({ block: 'start' });
  }, []);
  useEffect(() => {
    recipeCountRef.current = recipes.length;
  }, [recipes.length]);

  // Saved-template counts follow every write to the shared template store,
  // from this tab (the change event) or another (the storage event).
  const [templateCounts, setTemplateCounts] = useState(countTemplates);
  useEffect(() => {
    const refresh = (): void => setTemplateCounts(countTemplates());
    window.addEventListener(TEMPLATES_CHANGED_EVENT, refresh);
    window.addEventListener('storage', refresh);
    return () => {
      window.removeEventListener(TEMPLATES_CHANGED_EVENT, refresh);
      window.removeEventListener('storage', refresh);
    };
  }, []);

  return (
    <div data-testid="recipes-page" className="min-w-0 space-y-4">
      <header>
        <h2 className="text-lg font-semibold text-[var(--text-primary)]">Recipes</h2>
        <p className={NOTE_CLASS}>
          Build recipes, recipe grids and templates on their own. Nothing here changes the workflow
          builder until you choose Use in builder. Saved templates are shared with the builder.
        </p>
      </header>

      {fileId ? (
        <p
          data-testid="recipes-dataset"
          className="flex min-w-0 flex-wrap items-center gap-1.5 text-xs text-[var(--text-muted)]"
        >
          <Database className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
          <span className="min-w-0 break-words">
            Preview and Recommend steps use the loaded dataset
            {fileName ? `, ${fileName}` : ''}
            {outcomeColumn ? ` (outcome ${outcomeColumn})` : ''}.
          </span>
        </p>
      ) : (
        <div
          role="status"
          data-testid="recipes-no-dataset"
          className="flex min-w-0 flex-wrap items-center gap-x-3 gap-y-2 rounded-lg border border-[var(--border-primary)] bg-[var(--bg-secondary)] px-3 py-2"
        >
          <Database className="h-4 w-4 shrink-0 text-[var(--text-muted)]" aria-hidden="true" />
          <span className="min-w-0 flex-1 basis-48 text-xs text-[var(--text-secondary)]">
            No dataset is loaded. Preview and Recommend steps need one; everything else works
            without it.
          </span>
          <button
            type="button"
            data-testid="recipes-go-to-data"
            onClick={() => navigateToWorkflow('data')}
            className={BUTTON_CLASS}
          >
            Open the Data tab
            <ArrowRight className="h-3.5 w-3.5" aria-hidden="true" />
          </button>
        </div>
      )}

      <WorkflowStoreContext.Provider value={useRecipesPageStore}>
        <section ref={studioRef} aria-labelledby="recipes-builder-heading" className={CARD_CLASS}>
          <div className="mb-3 flex flex-wrap items-start justify-between gap-2">
            <div className="min-w-0">
              <h3 id="recipes-builder-heading" className={HEADING_CLASS}>
                Recipe builder
              </h3>
              <p className={NOTE_CLASS}>Add steps, reorder them and set their parameters.</p>
            </div>
            <button
              type="button"
              data-testid="recipes-use-in-builder"
              onClick={useInBuilder}
              disabled={!activeRecipe}
              className={PRIMARY_BUTTON_CLASS}
            >
              Use in builder
              <ArrowRight className="h-3.5 w-3.5" aria-hidden="true" />
            </button>
          </div>
          {sent && (
            <p
              role="status"
              data-testid="recipes-sent"
              className="mb-3 flex min-w-0 flex-wrap items-center gap-x-3 gap-y-1 text-xs text-[var(--text-secondary)]"
            >
              <span className="min-w-0">{sent}</span>
              <button
                type="button"
                onClick={() => navigateToWorkflow('build')}
                className="font-medium text-[var(--accent-text)] underline-offset-2 hover:underline focus:outline-none focus-visible:ring-2 focus-visible:ring-[var(--ring)]"
              >
                Open Build &amp; Execute
              </button>
            </p>
          )}
          <RecipeStudio onActiveRecipeChange={setActiveRecipeId} />
        </section>

        <section aria-labelledby="recipes-code-heading" className={CARD_CLASS}>
          <h3 id="recipes-code-heading" className={HEADING_CLASS}>
            Python code
          </h3>
          <p className={`${NOTE_CLASS} mb-3`}>
            The selected recipe{activeRecipe ? `, ${activeRecipe.name},` : ''} as py_recipes code.
          </p>
          <RecipeCodePane recipe={activeRecipe} dateColumn={dateColumn} groupColumn={groupColumn} />
        </section>

        <section aria-labelledby="recipes-grid-heading" className={CARD_CLASS}>
          <h3 id="recipes-grid-heading" className={HEADING_CLASS}>
            Recipe grid
          </h3>
          <p className={`${NOTE_CLASS} mb-3`}>
            Stages with alternative steps and parameter values expand into one recipe per
            combination. The expanded recipes are added to the recipe builder on this page.
          </p>
          {gridNote && (
            <p role="status" data-testid="recipes-grid-note" className="mb-3 text-xs text-[var(--text-secondary)]">
              {gridNote}
            </p>
          )}
          <RecipeGridBuilder
            availableColumns={[]}
            targetColumn={outcomeColumn ?? 'outcome'}
            onApply={onGridApplied}
            recipesOnly
          />
        </section>
      </WorkflowStoreContext.Provider>

      <section aria-labelledby="recipes-templates-heading" className={CARD_CLASS}>
        <h3 id="recipes-templates-heading" className={HEADING_CLASS}>
          Templates
        </h3>
        <p className={NOTE_CLASS}>
          Templates are saved in this browser and shared with the workflow builder. Save and load
          them from the menus above; export them to a file to move them to another browser.
        </p>
        <ul
          data-testid="recipes-template-counts"
          className="my-3 flex flex-wrap gap-x-4 gap-y-1 text-xs text-[var(--text-secondary)]"
        >
          {TRANSFER_KINDS.map((kind) => (
            <li key={kind}>
              <span className="num font-semibold tabular-nums text-[var(--text-primary)]">
                {templateCounts[kind]}
              </span>{' '}
              {TRANSFER_KIND_LABELS[kind]}
            </li>
          ))}
        </ul>
        <TemplateTransfer variant="buttons" />
      </section>
    </div>
  );
}
