/**
 * FormulaGridPreview
 * Shows the generated formula list, lets the user select models,
 * then applies the grid to the workflow store as recipes × models in 'cross' mode.
 */

import { useEffect, useMemo, useState } from 'react';
import { ChevronDown, ChevronUp, AlertTriangle, Grid3x3 } from 'lucide-react';
import { MODEL_CATEGORIES } from '../../data/modelDefinitions';
import { genId } from '../../utils/genId';
import { evaluateGridSizeGuard } from './recipeGridExpand';
import { useWorkflowStore } from '../../store/workflowStore';
import type { RecipeConfig, ModelConfig } from '../../store/workflowStore';
import { buildFormulaRecipes, pickScreeningRecipe } from './formulaGridApply';
import { getVariableShortlistById } from '../../features/workflow/templateStore';
import { provenanceFromShortlist } from '../../features/workflow/variableShortlist';

// Categories shown in the model selection panel (skip niche/heavy categories)
const SHOWN_CATEGORIES = new Set(['Linear', 'Tree-Based', 'Boosting', 'Time Series']);

interface FormulaGridPreviewProps {
  formulas: string[];
  target: string;
  onBack: () => void;
  onApply: () => void;
}

// QW3: a wizard formula-apply path that calls setRecipes() REPLACES the entire
// recipes array, silently discarding any step pipeline the user built in
// RecipeManager. Treat recipes as "user-built" (worth a confirm) when any recipe
// carries steps, or there is more than the single seed recipe. A freshly-seeded
// single empty recipe (formula `outcome ~ .`, 0 steps) is NOT user-built — those
// apply silently as before. Shared by all three replace paths (modeA/B/C).
// Co-locating these pure helpers with the component trips the fast-refresh rule,
// but they are stable functions (not components), so the disable is safe —
// mirroring the established pattern in ConformalConfig.tsx.
// eslint-disable-next-line react-refresh/only-export-components
export function hasUserBuiltRecipes(
  recipes: ReadonlyArray<{ steps: ReadonlyArray<unknown> }>
): boolean {
  return recipes.length > 1 || recipes.some((r) => r.steps.length > 0);
}

// QW3: themed-Modal isn't readily available to these apply handlers (they fire
// from button onClick outside a render with modal state), so we reuse the app's
// existing native confirm pattern (the RecipeManager Clear-All / Load-Template
// guards and AIResultsPreview's F-26 replace guard all use window.confirm). The
// message names the consequence so the user understands what is discarded.
const OVERWRITE_CONFIRM_MESSAGE =
  'This will replace your current recipe(s) and any steps you have added. Continue?';

const PRESERVE_STEPS_CONFIRM_MESSAGE =
  'This will replace your current recipe(s) with one recipe per formula. Screening steps will be copied onto each formula. Continue?';

// eslint-disable-next-line react-refresh/only-export-components
export function confirmRecipeOverwrite(
  recipes: ReadonlyArray<{ steps: ReadonlyArray<unknown> }>,
  options?: { preserveSteps?: boolean },
): boolean {
  if (!hasUserBuiltRecipes(recipes)) return true;
  const message = options?.preserveSteps
    ? PRESERVE_STEPS_CONFIRM_MESSAGE
    : OVERWRITE_CONFIRM_MESSAGE;
  return window.confirm(message);
}

export function FormulaGridPreview({ formulas, target: _target, onBack, onApply }: FormulaGridPreviewProps) {
  const { recipes, models: existingModels, setRecipes, setModels, setWorkflowSetConfig } =
    useWorkflowStore();

  // ----------------------------------------------------------------
  // Pre-select models: use existing store models, else 2 sensible defaults
  // ----------------------------------------------------------------
  function deriveInitialSelection(): string[] {
    if (existingModels.length > 0) {
      return existingModels.map((m) => `${m.type}/${m.engine}`);
    }
    // Defaults: XGBoost boost_tree and sklearn linear_reg
    return ['boost_tree/xgboost', 'linear_reg/sklearn'];
  }

  const [selectedModelIds, setSelectedModelIds] = useState<string[]>(deriveInitialSelection);
  const [expandedCategories, setExpandedCategories] = useState<Set<string>>(new Set(SHOWN_CATEGORIES));
  const [sizeAcknowledged, setSizeAcknowledged] = useState(false);
  // Default ON: Formula Grid used to wipe screening steps (steps: []). Keeping
  // the winning recipe's pipeline on every formula is the screening → grid
  // handoff; uncheck to apply formulas on a clean recipe.
  const [preserveScreeningSteps, setPreserveScreeningSteps] = useState(true);
  const stepBearingRecipes = useMemo(
    () => recipes.filter((r) => r.steps.length > 0),
    [recipes],
  );
  const [sourceRecipeId, setSourceRecipeId] = useState<string>(
    () => pickScreeningRecipe(recipes)?.id ?? '',
  );

  // Keep selection valid if store changes upstream
  useEffect(() => {
    setSelectedModelIds(deriveInitialSelection());
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  // ----------------------------------------------------------------
  // Derived counts
  // ----------------------------------------------------------------
  const nFormulas = formulas.length;
  const nModels = selectedModelIds.length;
  const totalWorkflows = nFormulas * nModels;
  const showFormulaCount = Math.min(nFormulas, 10);
  const hiddenCount = nFormulas - showFormulaCount;

  // Large-grid guardrail: model selection happens HERE (the builder's own
  // guard only sees the models configured BEFORE reaching this screen), so
  // bind the same shared guard to this mainline flow -- previously only an
  // informational (non-blocking) banner existed here.
  const sizeGuard = useMemo(
    () => evaluateGridSizeGuard(nFormulas, nModels, 'formulas'),
    [nFormulas, nModels],
  );
  const needsSizeAck = sizeGuard.exceedsThreshold && !sizeAcknowledged;

  useEffect(() => {
    if (!sizeGuard.exceedsThreshold) setSizeAcknowledged(false);
  }, [sizeGuard.exceedsThreshold]);

  // ----------------------------------------------------------------
  // Helpers
  // ----------------------------------------------------------------

  function toggleModel(modelId: string) {
    setSelectedModelIds((prev) =>
      prev.includes(modelId) ? prev.filter((id) => id !== modelId) : [...prev, modelId]
    );
  }

  function selectAllInCategory(categoryName: string) {
    const cat = MODEL_CATEGORIES.find((c) => c.name === categoryName);
    if (!cat) return;
    const ids = cat.models.flatMap((m) => m.engines.map((e) => `${m.type}/${e.name}`));
    setSelectedModelIds((prev) => Array.from(new Set([...prev, ...ids])));
  }

  function clearCategory(categoryName: string) {
    const cat = MODEL_CATEGORIES.find((c) => c.name === categoryName);
    if (!cat) return;
    const ids = new Set(cat.models.flatMap((m) => m.engines.map((e) => `${m.type}/${e.name}`)));
    setSelectedModelIds((prev) => prev.filter((id) => !ids.has(id)));
  }

  function toggleCategory(categoryName: string) {
    setExpandedCategories((prev) => {
      const next = new Set(prev);
      if (next.has(categoryName)) next.delete(categoryName);
      else next.add(categoryName);
      return next;
    });
  }

  // ----------------------------------------------------------------
  // Apply
  // ----------------------------------------------------------------

  function handleApply() {
    if (needsSizeAck) return; // gated until acknowledged via the warning panel
    const source = preserveScreeningSteps
      ? pickScreeningRecipe(recipes, sourceRecipeId || null)
      : null;
    // QW3: this REPLACES the entire recipes array — confirm before discarding a
    // user-built step pipeline. When steps are being cloned onto each formula
    // the copy still changes, so we still confirm, with a milder message.
    if (!confirmRecipeOverwrite(recipes, { preserveSteps: Boolean(source) })) return;

    const allModelDefs = MODEL_CATEGORIES.flatMap((c) => c.models);

    const activeId = useWorkflowStore.getState().activeShortlistId;
    const activeShortlist = activeId ? getVariableShortlistById(activeId) : null;
    const sourceShortlist = activeShortlist ? provenanceFromShortlist(activeShortlist) : null;

    const newRecipes: RecipeConfig[] = buildFormulaRecipes(
      formulas,
      source?.steps ?? [],
      sourceShortlist,
    );

    // One ModelConfig per selected model id (format: "type/engine"). Preserve
    // an EXISTING ModelConfig (its params/tune flags) when the user's
    // selection still includes it -- previously every apply rebuilt every
    // model from catalog defaults, silently wiping tuned hyperparameters even
    // though only the RECIPES are gated behind the overwrite confirm above.
    const existingById = new Map(existingModels.map((m) => [`${m.type}/${m.engine}`, m]));
    const newModels: ModelConfig[] = selectedModelIds.map((modelId) => {
      const existing = existingById.get(modelId);
      if (existing) return existing;

      const slashIdx = modelId.indexOf('/');
      const type = slashIdx >= 0 ? modelId.substring(0, slashIdx) : modelId;
      const engine = slashIdx >= 0 ? modelId.substring(slashIdx + 1) : '';
      const modelDef = allModelDefs.find((m) => m.type === type);
      return {
        id: genId(),
        name: modelDef?.name ?? type,
        type,
        engine: engine || modelDef?.defaultEngine || '',
        params:
          modelDef?.params.map((p) => ({
            name: p.name,
            value: p.default ?? null,
            tune: false,
          })) ?? [],
        enabled: true,
      };
    });

    setRecipes(newRecipes);
    setModels(newModels);
    setWorkflowSetConfig({ mode: 'cross' });
    onApply();
  }

  // ----------------------------------------------------------------
  // Render
  // ----------------------------------------------------------------

  return (
    <div className="flex flex-col h-full space-y-4 overflow-hidden">
      {/* ---- Header ---- */}
      <div className="flex items-center gap-3 flex-shrink-0">
        <div className="w-8 h-8 rounded-lg bg-[var(--surface-2)] flex items-center justify-center flex-shrink-0">
          <Grid3x3 className="w-4 h-4 text-[var(--on-surface-muted)]" />
        </div>
        <div className="flex-1 min-w-0">
          <h4 className="text-sm font-semibold text-[var(--on-surface)]">Formula Grid Preview</h4>
          <div className="flex flex-wrap gap-2 mt-1">
            <span className="inline-flex items-center px-2 py-0.5 rounded-full text-xs font-medium tabular-nums bg-[var(--surface-2)] text-[var(--on-surface)] border border-[var(--border)]">
              {nFormulas} formula{nFormulas !== 1 ? 's' : ''}
            </span>
            <span className="text-xs text-[var(--muted)] self-center">×</span>
            <span className="inline-flex items-center px-2 py-0.5 rounded-full text-xs font-medium tabular-nums bg-[var(--surface-2)] text-[var(--accent-text)] border border-[var(--border)]">
              {nModels} model{nModels !== 1 ? 's' : ''}
            </span>
            <span className="text-xs text-[var(--muted)] self-center">=</span>
            <span className="inline-flex items-center px-2 py-0.5 rounded-full text-xs font-medium tabular-nums bg-[var(--surface-2)] text-[var(--on-surface)] border border-[var(--border)]">
              {totalWorkflows} workflow{totalWorkflows !== 1 ? 's' : ''}
            </span>
          </div>
        </div>
      </div>

      {/* ---- Scrollable body ---- */}
      <div className="flex-1 overflow-y-auto space-y-4 min-h-0">
        {/* Large-grid guardrail: warn + require explicit acknowledgement before
            Apply is enabled -- model selection happens on THIS screen, so this
            is the mainline flow the guard must actually bind to. */}
        {sizeGuard.exceedsThreshold && (
          <div
            data-testid="formula-grid-preview-size-warning"
            role="alert"
            className="flex items-start gap-2 p-3 rounded-lg bg-[var(--surface)] border border-[var(--warning)]"
          >
            <AlertTriangle className="w-4 h-4 text-[var(--warning)] flex-shrink-0 mt-0.5" />
            <div className="space-y-1.5 text-xs text-[var(--warning-text)]">
              <p className="font-semibold tabular-nums">
                {nFormulas} formulas × {nModels} models = {totalWorkflows} total runs.
              </p>
              <ul className="list-disc list-inside space-y-0.5">
                {sizeGuard.reasons.map((reason) => (
                  <li key={reason}>{reason}</li>
                ))}
              </ul>
              <label className="mt-1 flex items-center gap-2 cursor-pointer">
                <input
                  type="checkbox"
                  data-testid="formula-grid-preview-size-ack"
                  checked={sizeAcknowledged}
                  onChange={(e) => setSizeAcknowledged(e.target.checked)}
                  className="rounded border-[var(--border)]"
                />
                I understand this launches a large run — continue anyway.
              </label>
            </div>
          </div>
        )}

        {/* ---- Formula list ---- */}
        <div>
          <h5 className="text-xs font-semibold text-[var(--on-surface-muted)] uppercase tracking-wider mb-2">
            Generated Formulas
          </h5>
          <div className="border border-[var(--border)] rounded-lg overflow-hidden">
            <table className="w-full text-xs">
              <thead>
                <tr className="bg-[var(--surface-2)]">
                  <th className="text-left px-3 py-2 font-medium text-[var(--on-surface-muted)] w-8">#</th>
                  <th className="text-left px-3 py-2 font-medium text-[var(--on-surface-muted)]">Formula</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[var(--border)]">
                {formulas.slice(0, showFormulaCount).map((formula, i) => (
                  <tr key={i} className="hover:bg-[var(--state-hover)]">
                    <td className="px-3 py-1.5 text-[var(--muted)] font-mono tabular-nums">{i + 1}</td>
                    <td className="px-3 py-1.5 font-mono text-[var(--on-surface-muted)] truncate max-w-0">
                      <span title={formula}>
                        {formula.length > 60 ? `${formula.substring(0, 60)}…` : formula}
                      </span>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
            {hiddenCount > 0 && (
              <div className="px-3 py-2 text-xs text-[var(--muted)] bg-[var(--surface-2)] border-t border-[var(--border)] tabular-nums">
                … and {hiddenCount} more formula{hiddenCount !== 1 ? 's' : ''}
              </div>
            )}
          </div>
        </div>

        {/* ---- Keep screening steps ---- */}
        <div
          data-testid="formula-grid-preserve-steps"
          className="border border-[var(--border)] rounded-lg p-3 bg-[var(--surface-2)] space-y-2"
        >
          <label className="flex items-start gap-2 cursor-pointer">
            <input
              type="checkbox"
              data-testid="formula-grid-preserve-steps-ack"
              checked={preserveScreeningSteps}
              onChange={(e) => setPreserveScreeningSteps(e.target.checked)}
              className="mt-0.5 w-3.5 h-3.5 rounded accent-[var(--primary)] flex-shrink-0"
            />
            <span>
              <span className="text-sm font-medium text-[var(--on-surface)]">
                Keep screening steps on each formula
              </span>
              <span className="block text-xs text-[var(--on-surface-muted)] mt-0.5">
                Copies the selected recipe&apos;s pipeline onto every formula so the
                second wave does not drop lag / transform / filter steps. Uncheck
                to apply formulas on a clean recipe.
              </span>
            </span>
          </label>
          {preserveScreeningSteps && stepBearingRecipes.length > 1 && (
            <label className="block text-xs text-[var(--on-surface-muted)]">
              Copy steps from
              <select
                data-testid="formula-grid-source-recipe"
                value={sourceRecipeId}
                onChange={(e) => setSourceRecipeId(e.target.value)}
                className="
                  mt-1 w-full rounded-lg border border-[var(--border)]
                  bg-[var(--surface)] text-[var(--on-surface)]
                  px-2 py-1.5 text-xs
                  focus:outline-none focus:ring-2 focus:ring-[var(--primary)]
                "
              >
                {stepBearingRecipes.map((r) => (
                  <option key={r.id} value={r.id}>
                    {r.name} ({r.steps.length} step{r.steps.length === 1 ? '' : 's'})
                  </option>
                ))}
              </select>
            </label>
          )}
          {preserveScreeningSteps && stepBearingRecipes.length === 0 && (
            <p className="text-xs text-[var(--muted)]">
              No recipe currently has steps — formulas will apply with an empty pipeline.
            </p>
          )}
        </div>

        {/* ---- Model Selection ---- */}
        <div>
          <h5 className="text-xs font-semibold text-[var(--on-surface-muted)] uppercase tracking-wider mb-2">
            Select Models
          </h5>
          <p className="text-xs text-[var(--on-surface-muted)] mb-2">
            Run all formulas against each selected model.
          </p>

          <div className="space-y-2">
            {MODEL_CATEGORIES.filter((cat) => SHOWN_CATEGORIES.has(cat.name)).map((cat) => {
              const isExpanded = expandedCategories.has(cat.name);
              const catModelIds = cat.models.flatMap((m) => m.engines.map((e) => `${m.type}/${e.name}`));
              const selectedInCat = catModelIds.filter((id) => selectedModelIds.includes(id)).length;

              return (
                <div
                  key={cat.name}
                  className="border border-[var(--border)] rounded-lg overflow-hidden"
                >
                  {/* Category header */}
                  <div className="flex items-center gap-2 px-3 py-2 bg-[var(--surface-2)]">
                    <button
                      onClick={() => toggleCategory(cat.name)}
                      className="flex items-center gap-2 flex-1 text-left"
                    >
                      <span className="text-sm font-medium text-[var(--on-surface)]">{cat.name}</span>
                      {selectedInCat > 0 && (
                        <span className="inline-flex items-center px-1.5 py-0.5 rounded-full text-xs font-medium tabular-nums bg-[var(--surface)] text-[var(--accent-text)] border border-[var(--border)]">
                          {selectedInCat}
                        </span>
                      )}
                      <span className="ml-auto">
                        {isExpanded ? (
                          <ChevronUp className="w-3.5 h-3.5 text-[var(--muted)]" />
                        ) : (
                          <ChevronDown className="w-3.5 h-3.5 text-[var(--muted)]" />
                        )}
                      </span>
                    </button>

                    {/* Select all / Clear */}
                    <button
                      onClick={() => selectAllInCategory(cat.name)}
                      className="text-xs text-[var(--accent-text)] hover:underline flex-shrink-0"
                    >
                      All
                    </button>
                    <span className="text-[var(--border-strong)] text-xs">|</span>
                    <button
                      onClick={() => clearCategory(cat.name)}
                      className="text-xs text-[var(--on-surface-muted)] hover:underline flex-shrink-0"
                    >
                      Clear
                    </button>
                  </div>

                  {/* Model list */}
                  {isExpanded && (
                    <div className="divide-y divide-[var(--border)]">
                      {cat.models.map((modelDef) =>
                        modelDef.engines.map((eng) => {
                          const modelId = `${modelDef.type}/${eng.name}`;
                          const checked = selectedModelIds.includes(modelId);
                          return (
                            <label
                              key={modelId}
                              className="
                                flex items-center gap-2.5 px-3 py-2 cursor-pointer
                                hover:bg-[var(--state-hover)] transition-colors
                              "
                            >
                              <input
                                type="checkbox"
                                checked={checked}
                                onChange={() => toggleModel(modelId)}
                                className="w-3.5 h-3.5 rounded accent-[var(--primary)] flex-shrink-0"
                              />
                              <span className="text-sm text-[var(--on-surface-muted)] flex-1 min-w-0 truncate">
                                {modelDef.name}
                              </span>
                              <span className="text-xs px-1.5 py-0.5 rounded bg-[var(--surface-2)] text-[var(--on-surface-muted)] font-mono flex-shrink-0">
                                {eng.label}
                              </span>
                            </label>
                          );
                        })
                      )}
                    </div>
                  )}
                </div>
              );
            })}
          </div>
        </div>
      </div>

      {/* ---- Footer actions ---- */}
      <div className="flex items-center gap-3 pt-3 border-t border-[var(--border)] flex-shrink-0">
        <button
          onClick={onBack}
          className="
            px-4 py-2 text-sm font-medium rounded-lg
            border border-[var(--border)]
            text-[var(--on-surface-muted)]
            hover:bg-[var(--state-hover)]
            transition-colors
          "
        >
          ← Back
        </button>

        <div className="flex-1" />

        <button
          onClick={handleApply}
          disabled={nModels === 0 || nFormulas === 0 || needsSizeAck}
          data-testid="formula-grid-apply"
          className="
            px-4 py-2 text-sm font-semibold rounded-lg tabular-nums
            bg-[var(--primary)] hover:bg-[var(--primary-hover)] disabled:bg-[var(--surface-2)]
            text-[var(--on-primary)] disabled:text-[var(--muted)]
            transition-colors disabled:cursor-not-allowed
          "
        >
          Apply Grid ({totalWorkflows} workflow{totalWorkflows !== 1 ? 's' : ''})
        </button>
      </div>
      {needsSizeAck && (
        <p className="text-center text-xs text-[var(--muted)] -mt-1">
          Acknowledge the large-grid warning above to continue.
        </p>
      )}
    </div>
  );
}
