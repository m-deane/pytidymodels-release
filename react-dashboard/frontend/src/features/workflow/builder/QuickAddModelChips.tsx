import { Plus } from 'lucide-react';
import { getModelDefinition } from '../../../data/modelDefinitions';
import type { ModelConfig } from '../../../store/workflowStore';
import { missingPackagesNote, useModelAvailability } from './useModelAvailability';

/**
 * Tree ensembles are hidden by the gallery's forecasting Recommended filter, so
 * reaching one costs a search plus an add. These chips add one in a single tap.
 * Both depths use them: the Model headline at Guided and the Model panel header
 * at Standard and Expert. The gallery stays the path to every other model.
 */
export const QUICK_ADD_MODEL_TYPES = ['rand_forest', 'boost_tree'] as const;

const chipClass =
  'shell-hit inline-flex items-center gap-1 rounded-[var(--radius-pill)] border border-dashed border-[color-mix(in_srgb,var(--accent-text)_45%,transparent)] px-2.5 py-1 text-xs font-medium text-[var(--accent-text)] hover:bg-[var(--state-overlay)] hover:border-[var(--accent-text)] transition-colors duration-[var(--motion-fast)] ease-[var(--ease-standard)] focus:outline-none focus-visible:ring-2 focus-visible:ring-[var(--ring)]';

/** A chip is offered only while its type is absent, so a stray tap cannot duplicate it. */
export function QuickAddModelChips({
  models,
  onAdd,
  scope,
}: {
  models: ReadonlyArray<ModelConfig>;
  onAdd: (modelType: string) => void;
  /** Test-id scope: the headline and the panel both mount, so ids must differ. */
  scope: 'headline' | 'panel';
}) {
  // Same runtime check the gallery uses, so the one-tap path shows the same
  // "needs <package>" note; the model stays addable, as in the gallery.
  const availability = useModelAvailability(true);
  return (
    <>
      {QUICK_ADD_MODEL_TYPES.filter((t) => !models.some((m) => m.type === t)).map((type) => {
        const def = getModelDefinition(type);
        if (!def) return null;
        const note = missingPackagesNote(availability[type]);
        const noteId = `${scope}-quick-add-model-${type}-note`;
        return (
          <button
            key={type}
            type="button"
            className={chipClass}
            onClick={() => onAdd(type)}
            aria-label={`Quick add ${def.name}`}
            aria-describedby={note ? noteId : undefined}
            data-testid={`${scope}-quick-add-model-${type}`}
          >
            <Plus className="w-3.5 h-3.5" aria-hidden="true" />
            {def.name}
            {note && (
              <span id={noteId} className="text-[var(--warning-text)]">
                {note}
              </span>
            )}
          </button>
        );
      })}
    </>
  );
}
