import { useState, useCallback } from 'react';
import {
  ChefHat,
  Cpu,
  Trash2,
  Layers,
  FileText,
  Sparkles,
  X,
  Clock,
} from 'lucide-react';
import { Card, CardHeader, CardContent } from '../../../components/ui/Card';
import { Button } from '../../../components/ui/Button';
import { Badge } from '../../../components/ui/Badge';
import { Modal } from '../../../components/ui/Modal';

import { toast } from '../../../components/ui/toastStore';

import { useWorkflowStore, type RecipeConfig } from '../../../store/workflowStore';

import { WORKFLOW_TEMPLATES, TEMPLATE_CATEGORIES, getDifficultyColor, type WorkflowTemplate } from '../../../data/workflowTemplates';
import { TemplateLibraryStatus } from './TemplateLibraryStatus';

import { getSavedRecipeTemplates, deleteRecipeTemplate, getSavedWorkflowTemplates, deleteWorkflowTemplate, readUnifiedTemplates, writeUnifiedTemplates, type SavedRecipeTemplate, type SavedWorkflowTemplate } from '../templateStore';
import { toastWithUndo } from './sections';

export function TemplateSelector() {
  // Shown expanded by default (this is now the primary "start here" surface,
  // replacing the old StartFromTemplate preset card); the toggle below hides it.
  const [showTemplates, setShowTemplates] = useState(false);
  const [selectedCategory, setSelectedCategory] = useState<string | null>(null);
  // B2: browse-before-apply — selecting a template card opens it in the detail
  // panel (preview) instead of immediately replacing the build. Apply is an
  // explicit action in the detail panel (still routed through applyTemplate's
  // replace-confirm path).
  const [selectedTemplateId, setSelectedTemplateId] = useState<string | null>(null);
  // Loaded eagerly on mount (panel is open by default), then refreshed on each
  // re-open by toggleTemplates so newly-saved templates always appear.
  const [savedTemplates, setSavedTemplates] = useState<SavedRecipeTemplate[]>(() => getSavedRecipeTemplates());
  const [savedWorkflowTemplates, setSavedWorkflowTemplates] = useState<SavedWorkflowTemplate[]>(() => getSavedWorkflowTemplates());
  // P1-6: themed replace-confirmation instead of a native window.confirm().
  const [pendingReplaceTemplate, setPendingReplaceTemplate] = useState<WorkflowTemplate | null>(null);
  const { setRecipes, setModels, addRecipe, recipes, models, setWorkflowSetConfig, setConformalConfig, setTimeSeriesSplitConfig, dataConfig } = useWorkflowStore();

  // Load saved templates from localStorage whenever the panel transitions to
  // open. Reading external state belongs in the event handler, not an effect
  // (avoids a cascading setState-in-effect render).
  const toggleTemplates = useCallback(() => {
    setShowTemplates(prev => {
      const next = !prev;
      if (next) {
        setSavedTemplates(getSavedRecipeTemplates());
        setSavedWorkflowTemplates(getSavedWorkflowTemplates());
      }
      return next;
    });
  }, []);

  const applyWorkflowTemplate = (tmpl: SavedWorkflowTemplate) => {
    // Replace all recipes with template recipes
    const newRecipes = tmpl.recipes.map(recipeData => ({
      ...recipeData,
      id: `recipe-${Date.now()}-${Math.random().toString(36).slice(2, 11)}`,
      steps: recipeData.steps.map(step => ({
        ...step,
        id: `step-${Date.now()}-${Math.random().toString(36).slice(2, 11)}`,
      })),
    }));
    setRecipes(newRecipes);

    // Replace all models with template models
    const newModels = tmpl.models.map(modelData => ({
      ...modelData,
      id: `model-${Date.now()}-${Math.random().toString(36).slice(2, 11)}`,
    }));
    setModels(newModels);

    setWorkflowSetConfig(tmpl.workflowSetConfig);
    setConformalConfig(tmpl.conformalConfig);
    if (tmpl.timeSeriesSplitConfig) {
      setTimeSeriesSplitConfig(tmpl.timeSeriesSplitConfig);
    }
    toast.success(`Applied workflow template: ${tmpl.name}`);
    setShowTemplates(false);
  };

  const filteredTemplates = selectedCategory === 'custom'
    ? []
    : selectedCategory
      ? WORKFLOW_TEMPLATES.filter(t => t.category === selectedCategory)
      : WORKFLOW_TEMPLATES;

  // B2: the previewed template. Resolve from the full catalogue (not the
  // filtered slice) so a selection survives across category tabs, but only
  // surface it in the detail panel when it is part of the current filter.
  const selectedTemplate = selectedTemplateId
    ? WORKFLOW_TEMPLATES.find(t => t.id === selectedTemplateId) ?? null
    : null;
  const previewTemplate = selectedTemplate && filteredTemplates.some(t => t.id === selectedTemplate.id)
    ? selectedTemplate
    : null;

  // Switching category clears a now-hidden preview so the detail panel never
  // shows a template that isn't in the visible list.
  const selectCategory = (categoryId: string | null) => {
    setSelectedCategory(categoryId);
    setSelectedTemplateId(prev => {
      if (!prev) return prev;
      const stillVisible = categoryId === 'custom'
        ? false
        : categoryId
          ? WORKFLOW_TEMPLATES.some(t => t.id === prev && t.category === categoryId)
          : true;
      return stillVisible ? prev : null;
    });
  };

  const applyTemplate = (template: WorkflowTemplate) => {
    // F-26: applying a template REPLACES the current config. Confirm before
    // discarding a non-empty manual build so the action matches its copy.
    // P1-6: confirmation is a themed Modal, not a native window.confirm().
    if (recipes.length > 0 || models.length > 0) {
      setPendingReplaceTemplate(template);
      return;
    }
    applyTemplateNow(template);
  };

  const applyTemplateNow = (template: WorkflowTemplate) => {
    // Substitute the placeholder "outcome" with the actual outcome column
    const outcomeCol = dataConfig.outcomeColumn || 'outcome';

    // Replace all recipes with template recipes
    const newRecipes = template.recipes.map(recipeData => ({
      ...recipeData,
      id: `recipe-${Date.now()}-${Math.random().toString(36).slice(2, 11)}`,
      formula: recipeData.formula.replace(/^outcome\s*~/, `${outcomeCol} ~`),
      steps: recipeData.steps.map(step => ({
        ...step,
        id: `step-${Date.now()}-${Math.random().toString(36).slice(2, 11)}`,
      })),
    }));
    setRecipes(newRecipes);

    // Replace all models with template models
    const newModels = template.models.map(modelData => ({
      ...modelData,
      id: `model-${Date.now()}-${Math.random().toString(36).slice(2, 11)}`,
    }));
    setModels(newModels);

    toast.success(`Applied template: ${template.name}`);
    setShowTemplates(false);
  };

  return (
    <div className="mb-4">
      <Button
        variant={showTemplates ? 'primary' : 'outline'}
        size="sm"
        onClick={toggleTemplates}
        className="w-full sm:w-auto"
        aria-expanded={showTemplates}
        aria-label={showTemplates ? 'Hide workflow templates' : 'Show workflow templates'}
      >
        <Sparkles className="w-4 h-4 mr-2" />
        {showTemplates ? 'Hide Templates' : 'Show Templates'}
      </Button>

      {showTemplates && (
        <Card className="mt-3">
          <CardHeader>
            <div className="flex items-center gap-2 flex-1">
              <Sparkles className="w-5 h-5 text-[var(--warning)]" />
              <span>Workflow Templates</span>
              <Badge variant="info" size="sm">{WORKFLOW_TEMPLATES.length} templates</Badge>
            </div>
            <button
              onClick={() => setShowTemplates(false)}
              className="shell-hit inline-flex items-center justify-center p-1 rounded hover:bg-[var(--bg-tertiary)]"
              aria-label="Close templates"
            >
              <X className="w-4 h-4" />
            </button>
          </CardHeader>
          <CardContent>
            {/* Category Filter */}
            <div className="flex flex-wrap gap-2 mb-4">
              <button
                onClick={() => selectCategory(null)}
                className={`shell-hit px-3 py-1.5 rounded-md text-xs font-medium transition-colors duration-[var(--motion-fast)] ease-[var(--ease-standard)] ${
                  selectedCategory === null
                    ? 'bg-[var(--primary)] text-[var(--on-primary)]'
                    : 'bg-[var(--bg-tertiary)] text-[var(--text-secondary)] hover:bg-[var(--bg-hover)]'
                }`}
                aria-pressed={selectedCategory === null}
                aria-label="Show all template categories"
              >
                All
              </button>
              {TEMPLATE_CATEGORIES.map(cat => (
                <button
                  key={cat.id}
                  onClick={() => selectCategory(cat.id)}
                  className={`shell-hit px-3 py-1.5 rounded-md text-xs font-medium transition-colors duration-[var(--motion-fast)] ease-[var(--ease-standard)] ${
                    selectedCategory === cat.id
                      ? 'bg-[var(--primary)] text-[var(--on-primary)]'
                      : 'bg-[var(--bg-tertiary)] text-[var(--text-secondary)] hover:bg-[var(--bg-hover)]'
                  }`}
                  aria-pressed={selectedCategory === cat.id}
                  aria-label={`Filter by ${cat.name} category`}
                >
                  {cat.name}
                </button>
              ))}
            </div>

            {/* B2: Browse-before-apply. A scrollable LIST of templates (left)
                drives a DETAIL panel (right) so the user can read each
                template's full contents — recipe steps, model types, expected
                outputs — before committing. Selecting a list item is a pure
                preview; Apply is an explicit action in the detail panel that
                still routes through applyTemplate's replace-confirm path.
                Stacks to a single column below `md`. */}
            <div className="grid grid-cols-1 md:grid-cols-[minmax(0,16rem)_minmax(0,1fr)] gap-4">
              {/* Template list (preview selector) */}
              <div
                className="flex flex-col gap-2 max-h-96 overflow-y-auto overscroll-contain pr-1 md:border-r md:border-[var(--border-secondary)] md:pr-3"
                role="listbox"
                aria-label="Workflow templates"
              >
                {filteredTemplates.length === 0 ? (
                  <p className="text-xs text-[var(--text-muted)] p-3">
                    No templates in this category.
                  </p>
                ) : (
                  filteredTemplates.map(template => {
                    const isSelected = previewTemplate?.id === template.id;
                    return (
                      <button
                        key={template.id}
                        type="button"
                        role="option"
                        aria-selected={isSelected}
                        onClick={() => setSelectedTemplateId(template.id)}
                        className={`w-full p-3 rounded-lg border text-left transition-colors duration-[var(--motion-base)] ease-[var(--ease-standard)] ${
                          isSelected
                            ? 'border-[var(--primary)] bg-[color-mix(in_srgb,var(--primary)_10%,transparent)]'
                            : 'border-[var(--border-primary)] bg-[var(--bg-tertiary)] hover:border-[color-mix(in_srgb,var(--primary)_50%,transparent)] hover:bg-[var(--bg-hover)]'
                        }`}
                        aria-label={`Preview ${template.name} template: ${template.description}`}
                      >
                        <div className="flex items-start justify-between gap-2 mb-1">
                          <h4 className={`font-medium text-sm ${isSelected ? 'text-[var(--accent-text)]' : 'text-[var(--text-primary)]'}`}>
                            {template.name}
                          </h4>
                          <span className={`px-2 py-0.5 rounded text-xs font-medium flex-shrink-0 ${getDifficultyColor(template.difficulty)}`}>
                            {template.difficulty}
                          </span>
                        </div>
                        <p className="text-xs text-[var(--text-muted)] line-clamp-2 mb-1.5">
                          {template.description}
                        </p>
                        <div className="flex items-center gap-2 text-xs text-[var(--text-muted)] flex-wrap">
                          <span className="flex items-center gap-1">
                            <ChefHat className="w-3 h-3" />
                            {template.recipes.length} recipe{template.recipes.length !== 1 ? 's' : ''}
                          </span>
                          <span className="flex items-center gap-1">
                            <Cpu className="w-3 h-3" />
                            {template.models.length} model{template.models.length !== 1 ? 's' : ''}
                          </span>
                        </div>
                      </button>
                    );
                  })
                )}
              </div>

              {/* Detail panel (contents of the previewed template + Apply) */}
              <div className="min-w-0">
                {previewTemplate ? (
                  <div className="rounded-lg border border-[var(--border-primary)] bg-[var(--bg-tertiary)] p-4 space-y-4">
                    <div className="flex items-start justify-between gap-3">
                      <div className="min-w-0">
                        <h4 className="font-semibold text-sm text-[var(--text-primary)]">{previewTemplate.name}</h4>
                        <p className="text-xs text-[var(--text-muted)] mt-1">{previewTemplate.description}</p>
                        <div className="mt-2">
                          <TemplateLibraryStatus
                            templateId={previewTemplate.id}
                            dateColumn={dataConfig.dateColumn}
                          />
                        </div>
                      </div>
                      <span className={`px-2 py-0.5 rounded text-xs font-medium flex-shrink-0 ${getDifficultyColor(previewTemplate.difficulty)}`}>
                        {previewTemplate.difficulty}
                      </span>
                    </div>

                    {/* Recipe steps — the actual preprocessing this template runs */}
                    <div>
                      <div className="flex items-center gap-1.5 mb-1.5">
                        <ChefHat className="w-3.5 h-3.5 text-[var(--text-muted)]" aria-hidden="true" />
                        <span className="text-xs font-medium text-[var(--text-secondary)]">
                          Recipe steps ({previewTemplate.recipes.reduce((n, r) => n + r.steps.length, 0)})
                        </span>
                      </div>
                      {previewTemplate.recipes.every(r => r.steps.length === 0) ? (
                        <p className="text-xs text-[var(--text-muted)] italic">
                          No preprocessing steps — model fits on the raw formula.
                        </p>
                      ) : (
                        <div className="flex flex-wrap gap-1.5">
                          {previewTemplate.recipes.flatMap((recipe, ri) =>
                            recipe.steps.map((step, si) => (
                              <span
                                key={`${ri}-${si}-${step.type}`}
                                className="inline-flex items-center px-2 py-0.5 rounded text-xs bg-[var(--bg-secondary)] text-[var(--text-secondary)] border border-[var(--border-secondary)]"
                                title={step.category ? `${step.category} · ${step.type}` : step.type}
                              >
                                {step.name || step.type}
                              </span>
                            ))
                          )}
                        </div>
                      )}
                    </div>

                    {/* Models — what gets trained */}
                    <div>
                      <div className="flex items-center gap-1.5 mb-1.5">
                        <Cpu className="w-3.5 h-3.5 text-[var(--text-muted)]" aria-hidden="true" />
                        <span className="text-xs font-medium text-[var(--text-secondary)]">
                          Models ({previewTemplate.models.length})
                        </span>
                      </div>
                      <div className="flex flex-wrap gap-1.5">
                        {previewTemplate.models.map((model, mi) => (
                          <span
                            key={`${mi}-${model.type}`}
                            className="inline-flex items-center px-2 py-0.5 rounded text-xs bg-[color-mix(in_srgb,var(--info)_12%,transparent)] text-[var(--info-text)] border border-[color-mix(in_srgb,var(--info)_30%,transparent)]"
                            title={`${model.type}${model.engine ? ` · ${model.engine}` : ''}`}
                          >
                            {model.name || model.type}
                          </span>
                        ))}
                      </div>
                    </div>

                    {/* Expected outputs + best-for + time */}
                    {(previewTemplate.expectedOutputs || previewTemplate.bestFor || previewTemplate.estimatedTime) && (
                      <div className="space-y-1.5 text-xs">
                        {previewTemplate.bestFor && (
                          <p className="text-[var(--text-muted)]">
                            <span className="font-medium text-[var(--text-secondary)]">Best for: </span>
                            {previewTemplate.bestFor}
                          </p>
                        )}
                        {previewTemplate.expectedOutputs && (
                          <p className="text-[var(--text-muted)]">
                            <span className="font-medium text-[var(--text-secondary)]">Outputs: </span>
                            {previewTemplate.expectedOutputs}
                          </p>
                        )}
                        {previewTemplate.estimatedTime && (
                          <p className="text-[var(--text-muted)] flex items-center gap-1">
                            <Clock className="w-3 h-3" aria-hidden="true" />
                            {previewTemplate.estimatedTime}
                          </p>
                        )}
                      </div>
                    )}

                    {previewTemplate.tags.length > 0 && (
                      <div className="flex flex-wrap gap-1">
                        {previewTemplate.tags.map(tag => (
                          <span key={tag} className="text-xs text-[var(--text-muted)] px-1.5 py-0.5 rounded bg-[var(--bg-secondary)]">
                            #{tag}
                          </span>
                        ))}
                      </div>
                    )}

                    {/* Apply — the only surface that mutates the build; routes
                        through applyTemplate (replace-confirm when work exists). */}
                    <div className="pt-2 border-t border-[var(--border-secondary)] space-y-2">
                      <Button
                        variant="primary"
                        size="sm"
                        className="w-full justify-center"
                        onClick={() => applyTemplate(previewTemplate)}
                        aria-label={`Apply ${previewTemplate.name} template`}
                      >
                        <Sparkles className="w-4 h-4 mr-2" />
                        Apply template
                      </Button>
                      {(recipes.length > 0 || models.length > 0) && (
                        <p className="text-xs text-[var(--warning-text)] text-center">
                          Applying a template replaces your current recipes and models.
                        </p>
                      )}
                    </div>
                  </div>
                ) : (
                  <div className="h-full min-h-[8rem] flex flex-col items-center justify-center text-center rounded-lg border border-dashed border-[var(--border-secondary)] bg-[var(--bg-tertiary)] p-6">
                    <Sparkles className="w-6 h-6 text-[var(--text-muted)] opacity-50 mb-2" aria-hidden="true" />
                    <p className="text-sm text-[var(--text-secondary)]">Select a template to preview its contents</p>
                    <p className="text-xs text-[var(--text-muted)] mt-1">
                      See its recipe steps, models, and expected outputs before applying.
                    </p>
                  </div>
                )}
              </div>
            </div>

            {/* WF-5: Saved Recipe Templates */}
            {savedTemplates.length > 0 && selectedCategory !== 'custom' && (
              <div className="mt-4 pt-4 border-t border-[var(--border-secondary)]">
                <div className="flex items-center gap-2 mb-3">
                  <FileText className="w-4 h-4 text-[var(--text-muted)]" />
                  <span className="text-sm font-medium text-[var(--text-primary)]">Saved Recipe Templates</span>
                  <Badge variant="outline" size="sm">{savedTemplates.length}</Badge>
                </div>
                <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-2">
                  {savedTemplates.map(tmpl => (
                    <div
                      key={tmpl.id}
                      className="p-3 rounded-lg border border-[var(--border-primary)] bg-[var(--bg-tertiary)] flex items-start justify-between gap-2"
                    >
                      <button
                        onClick={() => {
                          const newRecipe: RecipeConfig = {
                            id: `recipe-${Date.now()}-${Math.random().toString(36).slice(2, 11)}`,
                            name: tmpl.name,
                            formula: tmpl.formula,
                            steps: tmpl.steps.map(s => ({
                              ...s,
                              id: `step-${Date.now()}-${Math.random().toString(36).slice(2, 11)}`,
                            })),
                          };
                          addRecipe(newRecipe);
                          toast.success(`Loaded template: ${tmpl.name}`);
                          setShowTemplates(false);
                        }}
                        className="flex-1 text-left"
                        aria-label={`Load saved template: ${tmpl.name}`}
                      >
                        <p className="text-sm font-medium text-[var(--text-primary)] hover:text-[var(--accent-text)] transition-colors duration-[var(--motion-fast)] ease-[var(--ease-standard)]">{tmpl.name}</p>
                        <p className="text-xs text-[var(--text-muted)]">
                          {tmpl.steps.length} steps · saved {new Date(tmpl.savedAt).toLocaleDateString()}
                        </p>
                      </button>
                      <button
                        onClick={() => {
                          // H-P1-23: one tap stays one tap; Undo restores the stored list.
                          const snapshot = readUnifiedTemplates();
                          deleteRecipeTemplate(tmpl.id);
                          setSavedTemplates(getSavedRecipeTemplates());
                          toastWithUndo(`Deleted template: ${tmpl.name}`, () => {
                            writeUnifiedTemplates(snapshot);
                            setSavedTemplates(getSavedRecipeTemplates());
                            setSavedWorkflowTemplates(getSavedWorkflowTemplates());
                          });
                        }}
                        className="shell-hit inline-flex items-center justify-center p-1 rounded hover:bg-[color-mix(in_srgb,var(--destructive)_20%,transparent)] text-[var(--text-muted)] hover:text-[var(--destructive-text)] transition-colors duration-[var(--motion-fast)] ease-[var(--ease-standard)]"
                        aria-label={`Delete saved template: ${tmpl.name}`}
                      >
                        <Trash2 className="w-3.5 h-3.5" />
                      </button>
                    </div>
                  ))}
                </div>
              </div>
            )}

            {/* WF-6: Saved Workflow Templates */}
            {savedWorkflowTemplates.length > 0 && (
              <div className="mt-4 pt-4 border-t border-[var(--border-secondary)]">
                <div className="flex items-center gap-2 mb-3">
                  <Layers className="w-4 h-4 text-[var(--text-muted)]" />
                  <span className="text-sm font-medium text-[var(--text-primary)]">Saved Workflow Templates</span>
                  <Badge variant="outline" size="sm">{savedWorkflowTemplates.length}</Badge>
                </div>
                <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-2">
                  {savedWorkflowTemplates.map(tmpl => (
                    <div
                      key={tmpl.id}
                      className="p-3 rounded-lg border border-[color-mix(in_srgb,var(--primary)_30%,transparent)] bg-[color-mix(in_srgb,var(--primary)_5%,transparent)] flex items-start justify-between gap-2"
                    >
                      <button
                        onClick={() => applyWorkflowTemplate(tmpl)}
                        className="flex-1 text-left"
                        aria-label={`Load workflow template: ${tmpl.name}`}
                      >
                        <p className="text-sm font-medium text-[var(--text-primary)] hover:text-[var(--accent-text)] transition-colors duration-[var(--motion-fast)] ease-[var(--ease-standard)]">{tmpl.name}</p>
                        <p className="text-xs text-[var(--text-muted)]">
                          {tmpl.recipes.length} recipe{tmpl.recipes.length !== 1 ? 's' : ''} · {tmpl.models.length} model{tmpl.models.length !== 1 ? 's' : ''} · saved {new Date(tmpl.savedAt).toLocaleDateString()}
                        </p>
                      </button>
                      <button
                        onClick={() => {
                          const snapshot = readUnifiedTemplates();
                          deleteWorkflowTemplate(tmpl.id);
                          setSavedWorkflowTemplates(getSavedWorkflowTemplates());
                          toastWithUndo(`Deleted workflow template: ${tmpl.name}`, () => {
                            writeUnifiedTemplates(snapshot);
                            setSavedTemplates(getSavedRecipeTemplates());
                            setSavedWorkflowTemplates(getSavedWorkflowTemplates());
                          });
                        }}
                        className="shell-hit inline-flex items-center justify-center p-1 rounded hover:bg-[color-mix(in_srgb,var(--destructive)_20%,transparent)] text-[var(--text-muted)] hover:text-[var(--destructive-text)] transition-colors duration-[var(--motion-fast)] ease-[var(--ease-standard)]"
                        aria-label={`Delete workflow template: ${tmpl.name}`}
                      >
                        <Trash2 className="w-3.5 h-3.5" />
                      </button>
                    </div>
                  ))}
                </div>
              </div>
            )}
          </CardContent>
        </Card>
      )}

      {/* P1-6: themed replace-confirmation (was window.confirm). */}
      <Modal
        isOpen={pendingReplaceTemplate !== null}
        onClose={() => setPendingReplaceTemplate(null)}
        title="Replace current configuration?"
        size="sm"
        footer={
          <>
            <Button variant="ghost" size="sm" onClick={() => setPendingReplaceTemplate(null)}>
              Cancel
            </Button>
            <Button
              variant="primary"
              size="sm"
              onClick={() => {
                if (pendingReplaceTemplate) applyTemplateNow(pendingReplaceTemplate);
                setPendingReplaceTemplate(null);
              }}
            >
              Replace
            </Button>
          </>
        }
      >
        <p className="text-sm text-[var(--text-secondary)]">
          Applying this template replaces your current recipes and models. Continue?
        </p>
      </Modal>
    </div>
  );
}

// ============================================
// Reload Data hook
// ============================================
//
// Recovery path for the "Selected file has no data" failure: the persisted
// workflow store deliberately STRIPS the large `parsedData` (columns / data /
// columnInfo / dtypes) from localStorage (see partialize in workflowStore.ts),
// so after a page reload the file metadata survives but the parsed rows/columns
// are gone — the data preview and target dropdown go empty until the user
// re-uploads. The backend still has the dataset under its file id, so we
// re-fetch it via the data-preview endpoint and write it back into the store.
//
// The response → ParsedCSV mapping here mirrors EXACTLY the hydration effect in
// DataUploadSection.tsx (the canonical transform) so the reloaded shape matches
// what the rest of the app expects, including the full-dataset dateRanges /
// groupStats enrichment carried on the preview payload.
