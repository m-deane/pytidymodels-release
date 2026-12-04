/**
 * GridStageEditor
 * Editable card for a single GridStage in the Recipe Grid Builder.
 *
 * A stage is a named "group" holding 1+ alternatives. Each alternative is a
 * step (with its params) or a skip (None). The stage contributes a number of
 * options equal to the sum of its alternatives' param-combination counts; that
 * count multiplies into the overall recipe grid count. Mirrors SlotEditor.tsx.
 */

import { ListX, Plus, Trash2 } from 'lucide-react';
import { genId } from '../../utils/genId';
import { GridAlternativeEditor } from './GridAlternativeEditor';
import { columnsForStep, seedGridParams } from './gridAlternativeSeed';
import { GridStageTemplateSaveButton } from './GridStageTemplateManager';
import { ALL_STEPS } from '../../data/recipeSteps';
import { paramComboCount } from './recipeGridExpand';
import type { GridAlternative, GridStage } from './recipeGridTypes';

interface GridStageEditorProps {
  stage: GridStage;
  stageIndex: number;
  onChange: (updated: GridStage) => void;
  onDelete: () => void;
  canDelete: boolean;
}

function makeStepAlternative(stepType: string): GridAlternative {
  return {
    id: genId(),
    kind: 'step',
    stepType,
    columns: columnsForStep(stepType),
    params: seedGridParams(stepType),
  };
}

function makeSkipAlternative(): GridAlternative {
  return { id: genId(), kind: 'skip', params: [] };
}

export function GridStageEditor({
  stage,
  stageIndex,
  onChange,
  onDelete,
  canDelete,
}: GridStageEditorProps) {
  const optionCount = stage.alternatives.reduce((sum, alt) => sum + paramComboCount(alt), 0);
  const hasSkip = stage.alternatives.some((a) => a.kind === 'skip');

  // ---- Mutators ----

  function updateLabel(name: string) {
    onChange({ ...stage, name });
  }

  function updateAlternative(id: string, updated: GridAlternative) {
    onChange({
      ...stage,
      alternatives: stage.alternatives.map((a) => (a.id === id ? updated : a)),
    });
  }

  function removeAlternative(id: string) {
    if (stage.alternatives.length <= 1) return;
    onChange({ ...stage, alternatives: stage.alternatives.filter((a) => a.id !== id) });
  }

  function addStepAlternative() {
    const stepType = ALL_STEPS[0]?.type ?? 'step_normalize';
    onChange({ ...stage, alternatives: [...stage.alternatives, makeStepAlternative(stepType)] });
  }

  function addSkipAlternative() {
    if (hasSkip) return;
    onChange({ ...stage, alternatives: [...stage.alternatives, makeSkipAlternative()] });
  }

  // ---- Render ----

  return (
    <div
      data-testid="grid-stage"
      className="border border-[var(--border)] rounded-lg bg-[var(--surface)] overflow-hidden"
    >
      {/* Header row */}
      <div className="flex items-center gap-2 px-3 py-2 bg-[var(--surface-2)] border-b border-[var(--border)]">
        <span className="flex-shrink-0 w-6 h-6 rounded-full bg-[var(--primary)] text-[var(--on-primary)] text-xs font-bold flex items-center justify-center tabular-nums">
          {stageIndex + 1}
        </span>

        <input
          type="text"
          value={stage.name}
          onChange={(e) => updateLabel(e.target.value)}
          data-testid="grid-stage-name"
          className="
            w-40 text-sm font-medium bg-transparent border-0 border-b border-dashed border-[var(--border-strong)]
            text-[var(--on-surface)] focus:outline-none focus:border-[var(--primary)]
            px-0 py-0.5
          "
          placeholder="Stage name"
        />

        {/* Stage option count */}
        <span
          data-testid="grid-stage-count"
          className="ml-auto inline-flex items-center px-2 py-0.5 rounded-full text-xs font-semibold tabular-nums bg-[var(--surface)] text-[var(--accent-text)] border border-[var(--border)]"
        >
          × {optionCount}
        </span>

        {/* Save THIS stage as a reusable template (load via the builder's
            "Add stage from template" menu). */}
        <GridStageTemplateSaveButton stage={stage} />

        <button
          onClick={onDelete}
          disabled={!canDelete}
          title={canDelete ? 'Remove stage' : 'Cannot remove the only stage'}
          className="
            flex-shrink-0 p-1 rounded text-[var(--muted)]
            hover:text-[var(--destructive-text)] hover:bg-[var(--state-hover)]
            disabled:opacity-30 disabled:cursor-not-allowed transition-colors
          "
        >
          <Trash2 className="w-3.5 h-3.5" />
        </button>
      </div>

      {/* Alternatives */}
      <div className="p-3 space-y-2">
        {stage.alternatives.map((alt, idx) => (
          <GridAlternativeEditor
            key={alt.id}
            alternative={alt}
            index={idx}
            onChange={(updated) => updateAlternative(alt.id, updated)}
            onDelete={() => removeAlternative(alt.id)}
            canDelete={stage.alternatives.length > 1}
          />
        ))}

        {/* Add buttons */}
        <div className="flex gap-2">
          <button
            onClick={addStepAlternative}
            data-testid="grid-add-alternative"
            className="
              flex items-center gap-1.5 flex-1 px-2.5 py-1.5 rounded-lg text-xs
              border-2 border-dashed border-[var(--border)]
              text-[var(--on-surface-muted)]
              hover:border-[var(--border-strong)] hover:bg-[var(--state-hover)]
              transition-colors
            "
          >
            <Plus className="w-3.5 h-3.5" />
            Add alternative
          </button>
          <button
            onClick={addSkipAlternative}
            disabled={hasSkip}
            data-testid="grid-add-skip"
            title={hasSkip ? 'This stage already has a skip option' : 'Add a None / skip option'}
            className="
              flex items-center gap-1.5 px-2.5 py-1.5 rounded-lg text-xs
              border-2 border-dashed border-[var(--border)]
              text-[var(--on-surface-muted)]
              hover:border-[var(--border-strong)] hover:bg-[var(--state-hover)]
              disabled:opacity-40 disabled:cursor-not-allowed
              transition-colors
            "
          >
            <ListX className="w-3.5 h-3.5" />
            Add skip option
          </button>
        </div>
      </div>
    </div>
  );
}
