/**
 * Inspector (selected-step editor) — the docked right zone of RecipeStudio.
 *
 * Hosts the FULL step editor that the classic RecipeManager
 * (UnifiedWorkflowBuilder.tsx, the `isEditing && stepDef` block) renders INLINE
 * inside each step card. Moving it into a docked panel means selecting a step
 * never reflows the centre pipeline list — the canvas rows stay collapsed/dense
 * while the live param + leak-safety controls live here.
 *
 * The editor is reproduced faithfully from the classic block: Presets selector,
 * Columns group (the SINGLE live leak-safety StepColumnSelector — QW1), Core
 * group (first three params) and Advanced group (the overflow). All four
 * data-testids (step-editor, step-editor-columns, step-editor-core,
 * step-editor-advanced) are preserved so the existing tests still assert them.
 *
 * DEPENDENCY DIRECTION: this zone reads DATA + mutators from the shared
 * RecipeStateContext and renders shared LEAF helpers (StepColumnSelector,
 * StepParamField). It must NEVER import from UnifiedWorkflowBuilder.tsx — the
 * builder is a sibling consumer of the same leaves, not a dependency (importing
 * it would form a cycle).
 */
import { useState } from 'react';
import { Settings, X, Trash2 } from 'lucide-react';
import { Card, CardHeader, CardContent } from '../../../components/ui/Card';
import { Badge } from '../../../components/ui/Badge';
import { Select } from '../../../components/ui/Select';
import { Switch } from '../../../components/ui/Switch';
import {
  DocsTriggerButton,
  QuickDocsModal,
} from '../../../components/workflow/QuickDocsModal';
import { getStepDefinition } from '../../../data/recipeSteps';
import type { StepConfig } from '../../../store/workflowStore';
import { useRecipeStateContext } from './RecipeStateContext';
import { StepColumnSelector } from './stepHelpers';
import { toastWithUndo } from '../builder/sections';
import { useScopedWorkflowStoreApi } from '../../../store/workflowStoreContext';
import { StepParamField } from './stepPresentation';
import type { InspectorProps } from './types';

/**
 * Calm empty state shown when nothing is selected (or a stale id no longer
 * resolves to a step). CT-1 plainspeak copy — no jargon.
 */
function InspectorEmptyState(): React.JSX.Element {
  return (
    <Card>
      <CardHeader>
        <Settings className="w-4 h-4 text-[var(--text-muted)]" aria-hidden="true" />
        <span>Inspector</span>
      </CardHeader>
      <CardContent>
        <div
          data-testid="recipe-studio-inspector-empty"
          className="flex flex-col items-center justify-center gap-2 py-10 text-center"
        >
          <Settings className="w-8 h-8 text-[var(--text-muted)] opacity-50" aria-hidden="true" />
          <p className="text-sm text-[var(--text-muted)]">Select a step to edit it here.</p>
        </div>
      </CardContent>
    </Card>
  );
}

export function Inspector({ stepId, onClose }: InspectorProps): React.JSX.Element {
  const {
    steps,
    selectedRecipeId,
    updateStep,
    removeStep,
    toggleStep,
    getAvailableColumns,
    dataConfig,
  } = useRecipeStateContext();
  const workflowStore = useScopedWorkflowStoreApi();

  // Local docs-modal coordination — mirrors the classic builder's per-manager
  // quickDocs state (the BookOpen trigger opens the same QuickDocsModal).
  const [quickDocs, setQuickDocs] = useState<{ type: 'model' | 'step'; itemType: string } | null>(
    null,
  );

  const step = stepId ? steps.find((s) => s.id === stepId) : undefined;

  // Null selection OR a stale id that no longer resolves → calm empty state.
  if (!step) {
    return <InspectorEmptyState />;
  }

  const stepDef = getStepDefinition(step.type);
  const availableColumns = getAvailableColumns();
  const recipeId = selectedRecipeId ?? '';

  // Adapter: StepParamField calls `onUpdate(recipeId, stepId, updates)` (its
  // signature mirrors the classic store mutator `updateStepInRecipe`), but the
  // shared context exposes `updateStep(stepId, patch)` — already bound to the
  // selected recipe. We drop the leading recipeId and forward the rest, so the
  // param fields write through the same recipe-scoped mutator every other zone
  // uses (no second source of truth for the active recipe id).
  const handleParamUpdate = (
    _recipeId: string,
    sid: string,
    updates: Partial<StepConfig>,
  ): void => updateStep(sid, updates);

  // Core = first three params; Advanced = the rest. Deterministic split (no
  // per-param heuristics); the Advanced group only appears when a step carries
  // more than three params.
  const coreParams = stepDef ? stepDef.params.slice(0, 3) : [];
  const advancedParams = stepDef ? stepDef.params.slice(3) : [];

  return (
    <>
      <Card>
        <CardHeader className="justify-between">
          <div className="flex items-center gap-2 min-w-0">
            <Settings className="w-4 h-4 text-[var(--text-muted)]" aria-hidden="true" />
            <span>Inspector</span>
            <Badge variant="outline" size="sm">
              {step.name}
            </Badge>
            <DocsTriggerButton
              type="step"
              itemType={step.type}
              itemName={step.name}
              onOpen={(t, it) => setQuickDocs({ type: t, itemType: it })}
            />
          </div>
          <div className="flex items-center gap-1">
            {/* Enable / disable the step (same mutator the canvas row uses). */}
            <Switch
              checked={step.enabled}
              onChange={(checked) => toggleStep(step.id, checked)}
              size="sm"
              aria-label={`${step.enabled ? 'Disable' : 'Enable'} ${step.name} step`}
            />
            <button
              type="button"
              onClick={() => {
                // H-P1-23: one tap stays one tap; Undo puts the steps back.
                const snapshot = steps;
                const recipeId = selectedRecipeId;
                removeStep(step.id);
                if (recipeId) {
                  toastWithUndo(`Removed ${step.name}`, () =>
                    workflowStore.getState().updateRecipe(recipeId, { steps: snapshot }),
                  );
                }
                onClose();
              }}
              className="shell-hit inline-flex items-center justify-center p-1.5 rounded hover:bg-[color-mix(in_srgb,var(--destructive)_20%,transparent)] text-[var(--text-muted)] hover:text-[var(--destructive-text)] transition-colors duration-[var(--motion-fast)] ease-[var(--ease-standard)]"
              aria-label={`Remove ${step.name} step`}
            >
              <Trash2 className="w-4 h-4" />
            </button>
            <button
              type="button"
              onClick={onClose}
              className="shell-hit inline-flex items-center justify-center p-1.5 rounded text-[var(--text-muted)] hover:bg-[var(--bg-hover)] hover:text-[var(--text-secondary)] transition-colors duration-[var(--motion-fast)] ease-[var(--ease-standard)] focus:outline-none focus-visible:ring-2 focus-visible:ring-[var(--ring)]"
              aria-label="Close inspector"
            >
              <X className="w-4 h-4" />
            </button>
          </div>
        </CardHeader>
        <CardContent>
          {/* step.type mono moniker line. */}
          <p className="text-xs text-[var(--text-muted)] font-mono mb-3">{step.type}</p>

          {!stepDef ? (
            <p className="text-sm text-[var(--text-muted)]">No editable parameters.</p>
          ) : (
            <div
              className={`space-y-4 ${!step.enabled ? 'opacity-40 pointer-events-none' : ''}`}
              data-testid="step-editor"
            >
              {/* Presets selector (only when the step ships presets). Applying a
                  preset shallow-merges its values over the current params. */}
              {stepDef.presets && stepDef.presets.length > 0 && (
                <div className="flex items-start gap-2">
                  <label className="text-xs text-[var(--text-muted)] w-24 mt-2">Preset</label>
                  <div className="flex-1">
                    <Select
                      value=""
                      onChange={(presetName) => {
                        const preset = stepDef.presets?.find((p) => p.name === presetName);
                        if (preset) {
                          updateStep(step.id, {
                            params: { ...step.params, ...preset.values },
                          });
                        }
                      }}
                      options={[
                        { value: '', label: 'Choose a preset...' },
                        ...stepDef.presets.map((p) => ({ value: p.name, label: p.name })),
                      ]}
                      className="w-48 text-xs"
                    />
                    <div className="mt-1 space-y-0.5">
                      {stepDef.presets.map((p) => (
                        <button
                          key={p.name}
                          type="button"
                          onClick={() =>
                            updateStep(step.id, {
                              params: { ...step.params, ...p.values },
                            })
                          }
                          className="block w-full text-left px-2 py-1 rounded text-xs hover:bg-[color-mix(in_srgb,var(--primary)_10%,transparent)] transition-colors duration-[var(--motion-fast)] ease-[var(--ease-standard)]"
                          title={p.description}
                        >
                          <span className="font-medium text-[var(--accent-text)]">{p.name}</span>
                          <span className="text-[var(--text-muted)] ml-1">— {p.description}</span>
                        </button>
                      ))}
                    </div>
                  </div>
                </div>
              )}

              {/* Columns group — the SINGLE live leak-safety column selector
                  (QW1). Non-inline variant: the full chip picker. The default
                  selector excludes the outcome, so the target is never
                  value-scaled by default. */}
              <div className="space-y-2" data-testid="step-editor-columns">
                <p className="text-xs font-medium uppercase tracking-wide text-[var(--text-muted)]">
                  Columns
                </p>
                <StepColumnSelector
                  stepType={step.type}
                  columns={step.columns}
                  availableColumns={availableColumns}
                  onColumnsChange={(columns) => updateStep(step.id, { columns })}
                />
              </div>

              {/* Core group — the primary params. */}
              {coreParams.length > 0 && (
                <div className="space-y-3" data-testid="step-editor-core">
                  <p className="text-xs font-medium uppercase tracking-wide text-[var(--text-muted)]">
                    Core
                  </p>
                  {coreParams.map((param) => (
                    <StepParamField
                      key={param.name}
                      param={param}
                      step={step}
                      recipeId={recipeId}
                      outcomeColumn={dataConfig.outcomeColumn ?? null}
                      availableColumns={availableColumns}
                      onUpdate={handleParamUpdate}
                    />
                  ))}
                </div>
              )}

              {/* Advanced group — the overflow params (only when a step carries
                  more than three). */}
              {advancedParams.length > 0 && (
                <div className="space-y-3" data-testid="step-editor-advanced">
                  <p className="text-xs font-medium uppercase tracking-wide text-[var(--text-muted)]">
                    Advanced
                  </p>
                  {advancedParams.map((param) => (
                    <StepParamField
                      key={param.name}
                      param={param}
                      step={step}
                      recipeId={recipeId}
                      outcomeColumn={dataConfig.outcomeColumn ?? null}
                      availableColumns={availableColumns}
                      onUpdate={handleParamUpdate}
                    />
                  ))}
                </div>
              )}
            </div>
          )}
        </CardContent>
      </Card>

      {/* Quick Docs Modal — opened by the BookOpen trigger in the header. */}
      {quickDocs && (
        <QuickDocsModal
          type={quickDocs.type}
          itemType={quickDocs.itemType}
          isOpen={true}
          onClose={() => setQuickDocs(null)}
        />
      )}
    </>
  );
}
