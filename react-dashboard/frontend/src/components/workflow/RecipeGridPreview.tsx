/**
 * RecipeGridPreview
 * Shows the materialised recipe variants, lets the user pick models, then
 * applies the grid to the workflow store.
 *
 * KEY divergences from FormulaGridPreview:
 *  - expandRecipeGrid emits POPULATED steps[] (one StepConfig per non-skip stage
 *    option, params resolved from the cross-product) — the whole point of the
 *    recipe grid versus the formula grid.
 *  - Apply APPENDS via addRecipe by default (non-destructive), preserving the
 *    user's hand-built recipes. A "Replace existing recipes" toggle switches to
 *    setRecipes + the shared confirmRecipeOverwrite guard for parity.
 */

import { useEffect, useMemo, useState } from 'react';
import { ChevronDown, ChevronUp, AlertTriangle, Layers3 } from 'lucide-react';
import { MODEL_CATEGORIES } from '../../data/modelDefinitions';
import { genId } from '../../utils/genId';
import { useScopedWorkflowStore } from '../../store/workflowStoreContext';
import type { ModelConfig } from '../../store/workflowStore';
import { evaluateRecipeGridGuard, expandRecipeGrid } from './recipeGridExpand';
import { confirmRecipeOverwrite } from './FormulaGridPreview';
import type { RecipeGridSpec } from './recipeGridTypes';

const SHOWN_CATEGORIES = new Set(['Linear', 'Tree-Based', 'Boosting', 'Time Series']);

interface RecipeGridPreviewProps {
  spec: RecipeGridSpec;
  onBack: () => void;
  onApply: () => void;
  /**
   * Add the generated recipes and nothing else: no model picker, and Apply
   * leaves the store's models and workflow-set mode alone. For a host that
   * builds recipes without a workflow around them (the Recipes page).
   */
  recipesOnly?: boolean;
}

export function RecipeGridPreview({
  spec,
  onBack,
  onApply,
  recipesOnly = false,
}: RecipeGridPreviewProps) {
  const {
    recipes,
    models: existingModels,
    addRecipe,
    setRecipes,
    setModels,
    setWorkflowSetConfig,
  } = useScopedWorkflowStore();

  // Materialise once per spec — the populated recipes power both the preview
  // list and the apply path (recomputed on apply so ids are fresh there).
  const previewRecipes = useMemo(() => expandRecipeGrid(spec), [spec]);

  // ---- Model pre-selection ----
  function deriveInitialSelection(): string[] {
    if (existingModels.length > 0) {
      return existingModels.map((m) => `${m.type}/${m.engine}`);
    }
    return ['boost_tree/xgboost', 'linear_reg/sklearn'];
  }

  const [selectedModelIds, setSelectedModelIds] = useState<string[]>(deriveInitialSelection);
  const [expandedCategories, setExpandedCategories] = useState<Set<string>>(
    new Set(SHOWN_CATEGORIES),
  );
  const [replaceExisting, setReplaceExisting] = useState(false);
  const [sizeAcknowledged, setSizeAcknowledged] = useState(false);

  useEffect(() => {
    setSelectedModelIds(deriveInitialSelection());
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  // ---- Derived counts ----
  const nRecipes = previewRecipes.length;
  // Recipes alone are not crossed with models, so they count once.
  const nModels = recipesOnly ? 1 : selectedModelIds.length;
  const totalWorkflows = nRecipes * nModels;
  const showCount = Math.min(nRecipes, 10);
  const hiddenCount = nRecipes - showCount;

  // Large-grid guardrail: model selection actually happens HERE (the builder's
  // own guard only sees the models configured BEFORE reaching this screen), so
  // bind the SAME shared guard to this mainline flow -- otherwise a user can
  // sidestep the builder's acknowledgement gate entirely by picking a large
  // model set on this screen, where only an informational (non-blocking)
  // banner existed before. Warn-only, same thresholds as the builder.
  const sizeGuard = useMemo(
    () => evaluateRecipeGridGuard(spec.stages, nModels),
    [spec.stages, nModels],
  );
  const needsSizeAck = sizeGuard.exceedsThreshold && !sizeAcknowledged;

  // Re-selecting models below the threshold invalidates a stale ack, so
  // re-crossing into a large grid later re-prompts.
  useEffect(() => {
    if (!sizeGuard.exceedsThreshold) setSizeAcknowledged(false);
  }, [sizeGuard.exceedsThreshold]);

  // ---- Helpers ----
  function toggleModel(modelId: string) {
    setSelectedModelIds((prev) =>
      prev.includes(modelId) ? prev.filter((id) => id !== modelId) : [...prev, modelId],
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

  // ---- Apply ----
  function handleApply() {
    if (needsSizeAck) return; // gated until acknowledged via the warning panel
    // Recompute with fresh ids at apply time.
    const newRecipes = expandRecipeGrid(spec);
    if (newRecipes.length === 0) return;

    if (replaceExisting) {
      // Destructive path — confirm before discarding a user-built pipeline.
      if (!confirmRecipeOverwrite(recipes)) return;
      setRecipes(newRecipes);
    } else {
      // Non-destructive default — APPEND to whatever the user already has.
      newRecipes.forEach((r) => addRecipe(r));
    }
    if (recipesOnly) {
      onApply();
      return;
    }

    // Build one ModelConfig per selected model id (format: "type/engine").
    // Preserve an EXISTING ModelConfig (its params/tune flags) when the user's
    // selection still includes it — the previous version always rebuilt every
    // model from catalog defaults, silently wiping tuned hyperparameters even
    // in the default "Append" mode that promises non-destructiveness. Only
    // newly-selected ids get a fresh default ModelConfig.
    const allModelDefs = MODEL_CATEGORIES.flatMap((c) => c.models);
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
    if (newModels.length > 0) setModels(newModels);

    // Cross the generated recipes × the chosen models.
    setWorkflowSetConfig({ mode: 'cross' });
    onApply();
  }

  // ---- Render ----
  return (
    <div className="flex flex-col h-full space-y-4 overflow-hidden">
      {/* Header */}
      <div className="flex items-center gap-3 flex-shrink-0">
        <div className="w-8 h-8 rounded-lg bg-[var(--surface-2)] flex items-center justify-center flex-shrink-0">
          <Layers3 className="w-4 h-4 text-[var(--on-surface-muted)]" />
        </div>
        <div className="flex-1 min-w-0">
          <h4 className="text-sm font-semibold text-[var(--on-surface)]">Recipe Grid Preview</h4>
          <div className="flex flex-wrap gap-2 mt-1">
            <span
              data-testid="recipe-grid-preview-count"
              className="inline-flex items-center px-2 py-0.5 rounded-full text-xs font-medium tabular-nums bg-[var(--surface-2)] text-[var(--on-surface)] border border-[var(--border)]"
            >
              {nRecipes} recipe{nRecipes !== 1 ? 's' : ''}
            </span>
            {!recipesOnly && (
              <>
                <span className="text-xs text-[var(--muted)] self-center">×</span>
                <span className="inline-flex items-center px-2 py-0.5 rounded-full text-xs font-medium tabular-nums bg-[var(--surface-2)] text-[var(--accent-text)] border border-[var(--border)]">
                  {nModels} model{nModels !== 1 ? 's' : ''}
                </span>
                <span className="text-xs text-[var(--muted)] self-center">=</span>
                <span className="inline-flex items-center px-2 py-0.5 rounded-full text-xs font-medium tabular-nums bg-[var(--surface-2)] text-[var(--on-surface)] border border-[var(--border)]">
                  {totalWorkflows} workflow{totalWorkflows !== 1 ? 's' : ''}
                </span>
              </>
            )}
          </div>
        </div>
      </div>

      {/* Scrollable body */}
      <div className="flex-1 overflow-y-auto space-y-4 min-h-0">
        {/* Large-grid guardrail: warn + require explicit acknowledgement before
            Apply is enabled -- model selection happens on THIS screen, so this
            is the mainline flow the guard must actually bind to. */}
        {sizeGuard.exceedsThreshold && (
          <div
            data-testid="recipe-grid-preview-size-warning"
            role="alert"
            className="flex items-start gap-2 p-3 rounded-lg bg-[var(--surface)] border border-[var(--warning)]"
          >
            <AlertTriangle className="w-4 h-4 text-[var(--warning)] flex-shrink-0 mt-0.5" />
            <div className="space-y-1.5 text-xs text-[var(--warning-text)]">
              <p className="font-semibold tabular-nums">
                {recipesOnly
                  ? `${nRecipes} recipes.`
                  : `${nRecipes} recipes × ${nModels} models = ${totalWorkflows} total runs.`}
              </p>
              <ul className="list-disc list-inside space-y-0.5">
                {sizeGuard.reasons.map((reason) => (
                  <li key={reason}>{reason}</li>
                ))}
              </ul>
              <label className="mt-1 flex items-center gap-2 cursor-pointer">
                <input
                  type="checkbox"
                  data-testid="recipe-grid-preview-size-ack"
                  checked={sizeAcknowledged}
                  onChange={(e) => setSizeAcknowledged(e.target.checked)}
                  className="rounded border-[var(--border)]"
                />
                I understand this launches a large run — continue anyway.
              </label>
            </div>
          </div>
        )}

        {/* Recipe list */}
        <div>
          <h5 className="text-xs font-semibold text-[var(--on-surface-muted)] uppercase tracking-wider mb-2">
            Generated Recipes
          </h5>
          <div className="border border-[var(--border)] rounded-lg divide-y divide-[var(--border)]">
            {previewRecipes.slice(0, showCount).map((recipe, i) => (
              <div
                key={recipe.id}
                data-testid="recipe-grid-preview-row"
                className="px-3 py-2 hover:bg-[var(--state-hover)]"
              >
                <div className="flex items-baseline gap-2">
                  <span className="text-[var(--muted)] font-mono text-xs tabular-nums">{i + 1}</span>
                  <span className="text-xs font-medium text-[var(--on-surface)] truncate">
                    {recipe.name}
                  </span>
                </div>
                {recipe.steps.length > 0 ? (
                  <div className="flex flex-wrap gap-1 mt-1">
                    {recipe.steps.map((s) => (
                      <span
                        key={s.id}
                        title={JSON.stringify(s.params)}
                        className="inline-flex items-center px-1.5 py-0.5 rounded text-xs font-mono bg-[var(--surface-2)] text-[var(--on-surface-muted)] border border-[var(--border)]"
                      >
                        {s.type.replace(/^step_/, '')}
                        {Object.keys(s.params).length > 0 && (
                          <span className="ml-1 text-[var(--accent-text)]">
                            {Object.entries(s.params)
                              .map(([k, v]) => `${k}=${v}`)
                              .join(',')}
                          </span>
                        )}
                      </span>
                    ))}
                  </div>
                ) : (
                  <p className="text-xs text-[var(--muted)] italic mt-1">no steps (base recipe)</p>
                )}
              </div>
            ))}
            {hiddenCount > 0 && (
              <div className="px-3 py-2 text-xs text-[var(--muted)] bg-[var(--surface-2)] tabular-nums">
                … and {hiddenCount} more recipe{hiddenCount !== 1 ? 's' : ''}
              </div>
            )}
          </div>
        </div>

        {/* Append / Replace choice */}
        <div>
          <h5 className="text-xs font-semibold text-[var(--on-surface-muted)] uppercase tracking-wider mb-2">
            How to apply
          </h5>
          <div className="space-y-1.5">
            <label className="flex items-center gap-2 text-xs text-[var(--on-surface-muted)] cursor-pointer">
              <input
                type="radio"
                name="recipe-grid-apply-mode"
                checked={!replaceExisting}
                onChange={() => setReplaceExisting(false)}
                className="accent-[var(--primary)]"
              />
              <span>
                <span className="font-medium text-[var(--on-surface)]">Append</span> — add the
                generated recipes alongside your existing ones (default)
              </span>
            </label>
            <label className="flex items-center gap-2 text-xs text-[var(--on-surface-muted)] cursor-pointer">
              <input
                type="radio"
                name="recipe-grid-apply-mode"
                data-testid="recipe-grid-replace-toggle"
                checked={replaceExisting}
                onChange={() => setReplaceExisting(true)}
                className="accent-[var(--primary)]"
              />
              <span>
                <span className="font-medium text-[var(--on-surface)]">Replace</span> — discard your
                current recipes and use only these
              </span>
            </label>
          </div>
        </div>

        {/* Model selection */}
        {!recipesOnly && (
        <div>
          <h5 className="text-xs font-semibold text-[var(--on-surface-muted)] uppercase tracking-wider mb-2">
            Select Models
          </h5>
          <p className="text-xs text-[var(--on-surface-muted)] mb-2">
            Run all recipes against each selected model.
          </p>

          <div className="space-y-2">
            {MODEL_CATEGORIES.filter((cat) => SHOWN_CATEGORIES.has(cat.name)).map((cat) => {
              const isExpanded = expandedCategories.has(cat.name);
              const catModelIds = cat.models.flatMap((m) =>
                m.engines.map((e) => `${m.type}/${e.name}`),
              );
              const selectedInCat = catModelIds.filter((id) => selectedModelIds.includes(id)).length;

              return (
                <div key={cat.name} className="border border-[var(--border)] rounded-lg overflow-hidden">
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

                  {isExpanded && (
                    <div className="divide-y divide-[var(--border)]">
                      {cat.models.map((modelDef) =>
                        modelDef.engines.map((eng) => {
                          const modelId = `${modelDef.type}/${eng.name}`;
                          const checked = selectedModelIds.includes(modelId);
                          return (
                            <label
                              key={modelId}
                              className="flex items-center gap-2.5 px-3 py-2 cursor-pointer hover:bg-[var(--state-hover)] transition-colors"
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
                        }),
                      )}
                    </div>
                  )}
                </div>
              );
            })}
          </div>
        </div>
        )}
      </div>

      {/* Footer */}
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
          disabled={nModels === 0 || nRecipes === 0 || needsSizeAck}
          data-testid="recipe-grid-apply"
          className="
            px-4 py-2 text-sm font-semibold rounded-lg tabular-nums
            bg-[var(--primary)] hover:bg-[var(--primary-hover)] disabled:bg-[var(--surface-2)]
            text-[var(--on-primary)] disabled:text-[var(--muted)]
            transition-colors disabled:cursor-not-allowed
          "
        >
          {recipesOnly
            ? `Add ${nRecipes} recipe${nRecipes !== 1 ? 's' : ''}`
            : `Apply Grid (${totalWorkflows} workflow${totalWorkflows !== 1 ? 's' : ''})`}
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
