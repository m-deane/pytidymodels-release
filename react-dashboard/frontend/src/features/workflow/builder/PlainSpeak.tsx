import { useState } from 'react';
import {
  Edit2,
  } from 'lucide-react';

import { useWorkflowStore } from '../../../store/workflowStore';

import { deriveRecipeSentence, deriveWillDoSentence } from '../buildExpressPlan';

import { RecipeCodeFallback } from './RecipeCodeFallback';

export function RecipePlainSpeak() {
  const { recipes, updateRecipe } = useWorkflowStore();
  const result = deriveRecipeSentence(recipes);
  const firstRecipe = recipes[0];
  const [editing, setEditing] = useState(false);
  const [draft, setDraft] = useState('');

  const startEdit = () => {
    setDraft(firstRecipe?.formula ?? '');
    setEditing(true);
  };
  const trimmed = draft.trim();
  const valid = /^[^~]+~.+$/.test(trimmed);
  // H-P1-30: an invalid draft is never dropped silently. The inline message
  // says what is wrong and the edit stays open until it is fixed or cancelled.
  const commit = () => {
    if (!firstRecipe || !valid) return;
    updateRecipe(firstRecipe.id, { formula: trimmed });
    setEditing(false);
  };

  // CT-1 fallback: no honest sentence. Show each recipe's formula up-front and
  // collapse its per-step code behind a per-recipe toggle (a flat code dump is
  // unreadable once a recipe grid expands to many recipes × steps).
  if (!result.valid) {
    return <RecipeCodeFallback recipes={recipes} />;
  }

  return (
    <div data-testid="recipe-plainspeak" className="space-y-2">
      <p className="text-sm text-[var(--on-surface)]">{result.sentence}</p>
      {firstRecipe && (
        editing ? (
          <div className="space-y-1">
            <div className="flex items-center gap-2">
              <input
                value={draft}
                onChange={(e) => setDraft(e.target.value)}
                onKeyDown={(e) => {
                  if (e.key === 'Enter') commit();
                  if (e.key === 'Escape') setEditing(false);
                }}
                // H-P1-30: commit on blur only when the formula parses.
                onBlur={() => { if (valid) commit(); }}
                autoFocus
                autoCapitalize="none"
                autoCorrect="off"
                spellCheck={false}
                aria-label="Edit recipe formula"
                aria-invalid={!valid && trimmed.length > 0}
                aria-describedby="recipe-formula-error"
                className="num flex-1 text-xs font-[var(--font-mono)] font-mono px-2 py-1 rounded border border-[var(--border)] bg-[var(--surface)] text-[var(--on-surface)] focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[var(--ring)]"
              />
              {/* mousedown is held so the input keeps focus and blur does not
                  commit before Cancel/Save is handled. */}
              <button
                type="button"
                onMouseDown={(e) => e.preventDefault()}
                onClick={commit}
                disabled={!valid}
                className="shell-hit inline-flex items-center text-xs font-medium text-[var(--accent-text)] hover:underline disabled:opacity-50"
              >
                Save
              </button>
              <button
                type="button"
                onMouseDown={(e) => e.preventDefault()}
                onClick={() => setEditing(false)}
                className="shell-hit inline-flex items-center text-xs font-medium text-[var(--on-surface-muted)] hover:underline"
              >
                Cancel
              </button>
            </div>
            <p id="recipe-formula-error" role={valid ? undefined : 'alert'} className="text-xs text-[var(--destructive-text)] min-h-[1em]">
              {valid ? '' : 'Needs y ~ x (an outcome, a ~, then predictors)'}
            </p>
          </div>
        ) : (
          <button
            type="button"
            onClick={startEdit}
            className="num shell-hit inline-flex items-center gap-1.5 text-xs text-[var(--on-surface-muted)] hover:text-[var(--accent-text)] transition-colors duration-[var(--motion-fast)] ease-[var(--ease-standard)]"
          >
            <Edit2 className="w-3 h-3" aria-hidden="true" />
            <span className="font-[var(--font-mono)] font-mono">{firstRecipe.formula}</span>
          </button>
        )
      )}
    </div>
  );
}

/**
 * Execute depth-1 decision: the derived "Will do" line. CT-1 fallback echoes the
 * raw generated model/recipe code when no honest sentence can be built.
 */
export function ExecutePlainSpeak() {
  const { recipes, models, workflowSetConfig, timeSeriesSplitConfig } = useWorkflowStore();
  const result = deriveWillDoSentence(
    recipes,
    models,
    { tuningMethod: workflowSetConfig.tuningMethod },
    {
      cvEnabled: timeSeriesSplitConfig.cvEnabled,
      cumulative: timeSeriesSplitConfig.cumulative,
      folds: timeSeriesSplitConfig.slices ?? workflowSetConfig.cvFolds,
    },
  );

  if (!result.valid) {
    return (
      <pre
        data-testid="execute-plainspeak-raw"
        className="num text-xs font-[var(--font-mono)] font-mono whitespace-pre-wrap text-[var(--on-surface-muted)] bg-[var(--surface-2)] rounded p-2 overflow-x-auto"
      >
        {result.rawCode}
      </pre>
    );
  }
  return (
    <p data-testid="execute-plainspeak" className="num text-sm text-[var(--on-surface)]">
      {result.sentence}
    </p>
  );
}

