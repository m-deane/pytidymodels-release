/**
 * RecipeGridBuilder
 * Main container for Mode D (Recipe Grid Builder) in the Workflow Setup Wizard.
 *
 * Twin of FormulaGridBuilder, but for RECIPES instead of formulas. Users define
 * an ordered set of STAGES, each holding 1+ alternatives (a catalog step + its
 * params, or a "skip"/None). Every step param can be flipped to "multiple
 * values" — each value becomes a grid dimension. The cross-product of stage
 * alternatives × multi-value params × skips materialises into RecipeConfigs
 * with POPULATED steps[] (the headline divergence from the formula grid).
 *
 * Props mirror FormulaGridBuilder so the wizard wiring is identical.
 */

import { useEffect, useMemo, useState } from 'react';
import { Plus, Layers3, AlertTriangle } from 'lucide-react';
import { genId } from '../../utils/genId';
import { GridStageEditor } from './GridStageEditor';
import { RecipeGridPreview } from './RecipeGridPreview';
import { RecipeGridTemplateManager } from './RecipeGridTemplateManager';
import { GridStageTemplateMenu } from './GridStageTemplateManager';
import { columnsForStep, seedGridParams } from './gridAlternativeSeed';
import { computeRecipeGridCount, evaluateRecipeGridGuard } from './recipeGridExpand';
import type { GridAlternative, GridStage, RecipeGridSpec } from './recipeGridTypes';
import { useScopedWorkflowStore } from '../../store/workflowStoreContext';

const MAX_STAGES = 6;

interface RecipeGridBuilderProps {
  availableColumns: string[];
  targetColumn: string | null;
  onApply: () => void;
  // Reports whether `stages` has diverged from its initial seed, so a host
  // that can unmount this component on Back/Escape/backdrop-click (the
  // wizard drawer) can confirm before discarding an in-progress grid. Wiring
  // is opt-in: omitting it keeps prior (no-confirm) behavior.
  onDirtyChange?: (dirty: boolean) => void;
  // Generate recipes only: the preview offers no model picker and Apply adds
  // the recipes without touching models (see RecipeGridPreview).
  recipesOnly?: boolean;
}

// ------------------------------------------------------------------
// Seed helpers
// ------------------------------------------------------------------

function stepAlternative(stepType: string): GridAlternative {
  return {
    id: genId(),
    kind: 'step',
    stepType,
    columns: columnsForStep(stepType),
    params: seedGridParams(stepType),
  };
}

function skipAlternative(): GridAlternative {
  return { id: genId(), kind: 'skip', params: [] };
}

function seedStages(): GridStage[] {
  return [
    {
      id: genId(),
      name: 'scale',
      alternatives: [stepAlternative('step_normalize')],
    },
    {
      id: genId(),
      name: 'reduce',
      alternatives: [stepAlternative('step_pca'), skipAlternative()],
    },
  ];
}

// ------------------------------------------------------------------
// Component
// ------------------------------------------------------------------

export function RecipeGridBuilder({
  availableColumns: _availableColumns,
  targetColumn,
  onApply,
  onDirtyChange,
  recipesOnly = false,
}: RecipeGridBuilderProps) {
  // Snapshot the ORIGINAL seed once (not re-derived from seedStages(), which
  // mints fresh ids every call) so the dirty check below has a stable
  // baseline to diff the live `stages` against.
  const [initialStages] = useState<GridStage[]>(() => seedStages());
  const [stages, setStages] = useState<GridStage[]>(initialStages);
  const [step, setStep] = useState<'build' | 'preview'>('build');

  // `stages` is plain JSON (same contract RecipeGridTemplateManager relies on
  // for save/load), so a structural stringify-diff is a safe, cheap way to
  // detect edits without threading a separate per-field dirty flag.
  useEffect(() => {
    onDirtyChange?.(JSON.stringify(stages) !== JSON.stringify(initialStages));
  }, [stages, initialStages, onDirtyChange]);
  // Explicit acknowledgement of a very-large grid before advancing to preview.
  const [gridSizeAcknowledged, setGridSizeAcknowledged] = useState(false);

  // F-07 parity: inline outcome picker so the grid builder runs end-to-end
  // without leaving for the Data route.
  const { getAvailableColumns, setColumnRole, models } = useScopedWorkflowStore();
  const numericOutcomeOptions = getAvailableColumns().filter(
    (c) => c.dtype !== 'datetime64[ns]' && c.dtype !== 'object' && c.dtype !== 'category',
  );

  // The grid is formula-agnostic like the rest of the Studio: derive the
  // formula from the target column (same `${outcome} ~ .` fallback the
  // FormulaBuilder apply path uses).
  const formula = useMemo(() => `${targetColumn ?? 'outcome'} ~ .`, [targetColumn]);

  const recipeCount = computeRecipeGridCount(stages);

  // Large-grid guardrail: warn + require explicit acknowledgement before
  // advancing a very large product to preview (which is the launch path). The
  // store's configured model count is the forward-looking fan-out estimate
  // (the grid is later crossed with the selected models). Warn-only, NOT a
  // hard block — recomputed on every stage edit so the warning self-clears when
  // the grid is trimmed.
  const sizeGuard = useMemo(
    () => evaluateRecipeGridGuard(stages, recipesOnly ? 1 : models.length),
    [stages, models.length, recipesOnly],
  );

  // Editing the grid below the threshold invalidates a stale ack, so a later
  // re-expansion re-prompts.
  if (!sizeGuard.exceedsThreshold && gridSizeAcknowledged) {
    setGridSizeAcknowledged(false);
  }

  // Generate is possible if we have a target column and at least one stage with
  // a step alternative (a grid of pure skips has nothing to materialise).
  const canGenerate =
    targetColumn !== null &&
    stages.some((s) => s.alternatives.some((a) => a.kind === 'step'));

  // Block advancing to preview while a very-large grid is unacknowledged.
  const needsAck = sizeGuard.exceedsThreshold && !gridSizeAcknowledged;
  // The hard cap is NOT acknowledgement-gated -- no checkbox can override it;
  // the grid must actually be reduced (see RECIPE_GRID_HARD_CAP).
  const blockedByHardCap = sizeGuard.exceedsHardCap;

  function handleGenerate() {
    if (!canGenerate) return;
    if (blockedByHardCap) return;
    if (needsAck) return; // gated until acknowledged via the warning panel
    setStep('preview');
  }

  // ---- Stage management ----

  function addStage() {
    if (stages.length >= MAX_STAGES) return;
    setStages((prev) => [
      ...prev,
      {
        id: genId(),
        name: `stage ${prev.length + 1}`,
        alternatives: [stepAlternative('step_normalize')],
      },
    ]);
  }

  function updateStage(id: string, updated: GridStage) {
    setStages((prev) => prev.map((s) => (s.id === id ? updated : s)));
  }

  function removeStage(id: string) {
    if (stages.length <= 1) return;
    setStages((prev) => prev.filter((s) => s.id !== id));
  }

  // Append a stage loaded from a saved per-stage template. The menu hands us a
  // deep-cloned stage; we mint FRESH unique ids (stage + every alternative) so
  // the inserted stage never collides ids with the live grid.
  function addStageFromTemplate(stage: GridStage) {
    if (stages.length >= MAX_STAGES) return;
    const fresh: GridStage = {
      ...stage,
      id: genId(),
      alternatives: stage.alternatives.map((a) => ({ ...a, id: genId() })),
    };
    setStages((prev) => [...prev, fresh]);
  }

  // ---- Preview ----

  const spec: RecipeGridSpec = { formula, stages };

  if (step === 'preview') {
    return (
      <RecipeGridPreview
        spec={spec}
        onBack={() => setStep('build')}
        onApply={onApply}
        recipesOnly={recipesOnly}
      />
    );
  }

  // ---- Render: Build step ----

  return (
    <div className="flex flex-col h-full space-y-4 overflow-hidden">
      {/* Header */}
      <div className="flex-shrink-0 space-y-2.5">
        <div className="flex items-center gap-2.5">
          <div className="w-8 h-8 rounded-lg bg-[var(--surface-2)] flex items-center justify-center flex-shrink-0">
            <Layers3 className="w-4 h-4 text-[var(--on-surface-muted)]" />
          </div>
          <div>
            <h4 className="text-sm font-semibold text-[var(--on-surface)]">Recipe Grid Builder</h4>
            <p className="text-xs text-[var(--on-surface-muted)]">
              Define preprocessing stages and parameter sweeps to generate recipe combinations
            </p>
          </div>
        </div>

        {/* Toolbar — sits BELOW the heading so the title reads cleanly on its own
            line. Save / load the current grid as a template on the left; the
            live recipe-count badge on the right. */}
        <div className="flex items-center gap-2">
          {/* Save / load the current grid (formula + stages) as a template. */}
          <RecipeGridTemplateManager
            spec={spec}
            onLoad={(loaded) => {
              setStages(loaded.stages);
              setStep('build');
            }}
          />

          {/* Recipe count badge */}
          <span
            data-testid="recipe-grid-count"
            className="
              ml-auto inline-flex items-center px-2.5 py-1 rounded-full text-xs font-semibold tabular-nums
              bg-[var(--surface-2)] text-[var(--on-surface)]
              border border-[var(--border)]
            "
          >
            Will generate {recipeCount} recipe{recipeCount !== 1 ? 's' : ''}
          </span>
        </div>
      </div>

      {/* Inline target picker (F-07 parity) */}
      {!targetColumn && (
        <div className="flex-shrink-0">
          <label
            htmlFor="recipe-grid-outcome"
            className="block text-xs font-semibold text-[var(--on-surface-muted)] mb-1.5"
          >
            Target (outcome) column
            <span className="text-[var(--destructive-text)] ml-1">*</span>
          </label>
          <select
            id="recipe-grid-outcome"
            value=""
            onChange={(e) => {
              if (e.target.value) setColumnRole(e.target.value, 'outcome');
            }}
            className="
              w-full rounded-lg border border-[var(--border)]
              bg-[var(--surface)] text-[var(--on-surface)]
              px-3 py-2 text-sm
              focus:outline-none focus:ring-2 focus:ring-[var(--primary)] focus:border-[var(--primary)]
              transition-colors
            "
            aria-label="Select target (outcome) column"
          >
            <option value="">Select a target column…</option>
            {numericOutcomeOptions.map((c) => (
              <option key={c.name} value={c.name}>
                {c.name} ({c.dtype})
              </option>
            ))}
          </select>
          <p className="mt-1.5 flex items-center gap-1.5 text-xs text-[var(--on-surface-muted)]">
            <AlertTriangle className="w-3.5 h-3.5 flex-shrink-0" />
            Assign the column to predict — you can change it later on the Data route.
          </p>
        </div>
      )}

      {/* Scrollable body */}
      <div className="flex-1 overflow-y-auto space-y-4 min-h-0">
        <div className="space-y-3">
          <div>
            <h5 className="text-xs font-semibold text-[var(--on-surface-muted)]">
              Preprocessing Stages
            </h5>
            <p className="text-xs text-[var(--on-surface-muted)]">
              Each stage runs in order; alternatives within a stage (and parameter sweeps) cross to
              form recipes. The active formula{' '}
              <span className="font-mono text-[var(--accent-text)]">{formula}</span> is inherited by
              every generated recipe.
            </p>
          </div>

          {stages.map((stage, idx) => (
            <GridStageEditor
              key={stage.id}
              stage={stage}
              stageIndex={idx}
              onChange={(updated) => updateStage(stage.id, updated)}
              onDelete={() => removeStage(stage.id)}
              canDelete={stages.length > 1}
            />
          ))}

          {/* Add stage — blank stage, or one loaded from a saved stage template. */}
          <div className="flex items-center gap-2">
            <button
              onClick={addStage}
              disabled={stages.length >= MAX_STAGES}
              data-testid="recipe-grid-add-stage"
              className="
                flex items-center gap-2 flex-1 px-3 py-2 rounded-lg text-sm
                border-2 border-dashed border-[var(--border)]
                text-[var(--on-surface-muted)]
                hover:border-[var(--border-strong)] hover:bg-[var(--state-hover)]
                disabled:opacity-40 disabled:cursor-not-allowed
                transition-colors
              "
            >
              <Plus className="w-4 h-4" />
              Add Stage
              {stages.length >= MAX_STAGES && (
                <span className="ml-auto text-xs text-[var(--muted)]">
                  (max {MAX_STAGES} stages)
                </span>
              )}
            </button>

            <GridStageTemplateMenu
              onInsert={addStageFromTemplate}
              disabled={stages.length >= MAX_STAGES}
            />
          </div>
        </div>
      </div>

      {/* Footer */}
      <div className="pt-3 border-t border-[var(--border)] flex-shrink-0 space-y-2">
        {/* Hard cap: a genuine block, no checkbox can override it. */}
        {blockedByHardCap && (
          <div
            data-testid="recipe-grid-hard-cap"
            role="alert"
            className="
              rounded-lg border border-[var(--destructive)]
              bg-[var(--surface-2)] px-3 py-2.5 text-xs text-[var(--on-surface)]
            "
          >
            <div className="flex items-start gap-2">
              <AlertTriangle className="w-4 h-4 flex-shrink-0 text-[var(--destructive)] mt-0.5" />
              <div className="space-y-1.5">
                <p className="font-semibold text-[var(--destructive-text)]">
                  Grid too large to generate.
                </p>
                <ul className="list-disc list-inside text-[var(--on-surface-muted)] space-y-0.5">
                  {sizeGuard.reasons.map((reason) => (
                    <li key={reason}>{reason}</li>
                  ))}
                </ul>
              </div>
            </div>
          </div>
        )}

        {/* Large-grid guardrail: warn + require explicit acknowledgement. */}
        {sizeGuard.exceedsThreshold && !blockedByHardCap && (
          <div
            data-testid="recipe-grid-size-warning"
            role="alert"
            className="
              rounded-lg border border-[var(--warning-border,var(--border))]
              bg-[var(--warning-surface,var(--surface-2))] px-3 py-2.5 text-xs
              text-[var(--on-surface)]
            "
          >
            <div className="flex items-start gap-2">
              <AlertTriangle className="w-4 h-4 flex-shrink-0 text-[var(--destructive)] mt-0.5" />
              <div className="space-y-1.5">
                <p className="font-semibold">Large grid — this could take a while.</p>
                <ul className="list-disc list-inside text-[var(--on-surface-muted)] space-y-0.5">
                  {sizeGuard.reasons.map((reason) => (
                    <li key={reason}>{reason}</li>
                  ))}
                </ul>
                <label className="mt-1 flex items-center gap-2 text-[var(--on-surface)] cursor-pointer">
                  <input
                    type="checkbox"
                    data-testid="recipe-grid-size-ack"
                    checked={gridSizeAcknowledged}
                    onChange={(e) => setGridSizeAcknowledged(e.target.checked)}
                    className="rounded border-[var(--border)]"
                  />
                  I understand this launches a large run — continue anyway.
                </label>
              </div>
            </div>
          </div>
        )}

        <button
          onClick={handleGenerate}
          disabled={!canGenerate || needsAck || blockedByHardCap}
          data-testid="recipe-grid-generate"
          className="
            w-full px-4 py-2.5 text-sm font-semibold rounded-lg
            bg-[var(--primary)] hover:bg-[var(--primary-hover)] disabled:bg-[var(--surface-2)]
            text-[var(--on-primary)] disabled:text-[var(--muted)]
            transition-colors disabled:cursor-not-allowed
            flex items-center justify-center gap-2
          "
        >
          Generate Preview →
        </button>

        {!canGenerate ? (
          <p className="text-center text-xs text-[var(--muted)] mt-1.5">
            {!targetColumn
              ? 'Assign a target column first'
              : 'Add at least one step alternative to a stage'}
          </p>
        ) : (
          needsAck && (
            <p className="text-center text-xs text-[var(--muted)] mt-1.5">
              Acknowledge the large-grid warning above to continue.
            </p>
          )
        )}
      </div>
    </div>
  );
}
