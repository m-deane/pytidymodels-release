import { useState } from 'react';
import {
  ChevronDown,
  ChevronRight,
  } from 'lucide-react';

import { type RecipeConfig } from '../../../store/workflowStore';

import { generateRecipeBlocks } from '../../../utils/codeGenerator';

export function RecipeCodeFallback({ recipes }: { recipes: RecipeConfig[] }) {
  const blocks = generateRecipeBlocks(recipes);
  const [expanded, setExpanded] = useState<Set<string>>(() => new Set());
  const anyHasSteps = blocks.some((b) => b.stepLines.length > 0);
  const allOpen = anyHasSteps && blocks.every((b) => b.stepLines.length === 0 || expanded.has(b.id));

  const toggle = (id: string) =>
    setExpanded((prev) => {
      const next = new Set(prev);
      if (next.has(id)) next.delete(id);
      else next.add(id);
      return next;
    });
  const toggleAll = () =>
    setExpanded(
      allOpen ? new Set() : new Set(blocks.filter((b) => b.stepLines.length > 0).map((b) => b.id)),
    );

  return (
    <div data-testid="recipe-plainspeak-raw" className="space-y-1.5">
      <div className="flex items-center justify-between gap-2">
        <p className="text-xs text-[var(--on-surface-muted)]">
          {blocks.length} recipe{blocks.length !== 1 ? 's' : ''} — formula shown; expand to see each
          recipe&apos;s steps.
        </p>
        {anyHasSteps && (
          <button
            type="button"
            onClick={toggleAll}
            data-testid="recipe-plainspeak-toggle-all"
            className="shrink-0 text-xs font-medium text-[var(--accent-text)] hover:underline"
          >
            {allOpen ? 'Collapse all' : 'Expand all'}
          </button>
        )}
      </div>

      <div className="space-y-1.5">
        {blocks.map((block) => {
          const isOpen = expanded.has(block.id);
          const hasSteps = block.stepLines.length > 0;
          return (
            <div
              key={block.id}
              data-testid="recipe-plainspeak-recipe"
              className="rounded border border-[var(--border-primary)] bg-[var(--surface-2)]"
            >
              <button
                type="button"
                disabled={!hasSteps}
                onClick={() => hasSteps && toggle(block.id)}
                aria-expanded={hasSteps ? isOpen : undefined}
                aria-label={
                  hasSteps
                    ? `${isOpen ? 'Collapse' : 'Expand'} ${block.name} (${block.stepLines.length} steps)`
                    : undefined
                }
                className="w-full flex items-center gap-2 px-2 py-1.5 text-left hover:bg-[var(--bg-hover)] disabled:cursor-default disabled:hover:bg-transparent"
              >
                {hasSteps ? (
                  isOpen ? (
                    <ChevronDown className="w-3 h-3 shrink-0 text-[var(--text-muted)]" aria-hidden="true" />
                  ) : (
                    <ChevronRight className="w-3 h-3 shrink-0 text-[var(--text-muted)]" aria-hidden="true" />
                  )
                ) : (
                  <span className="w-3 h-3 shrink-0" aria-hidden="true" />
                )}
                <span className="shrink-0 text-xs font-medium text-[var(--on-surface)]">{block.name}</span>
                <span className="ml-auto shrink-0 text-xs uppercase tracking-wider text-[var(--text-muted)]">
                  {hasSteps ? `${block.stepLines.length} step${block.stepLines.length !== 1 ? 's' : ''}` : 'no steps'}
                </span>
              </button>
              <div className="px-2 pb-2">
                <code className="num block whitespace-pre-wrap break-words text-xs font-[var(--font-mono)] font-mono text-[var(--on-surface-muted)]">
                  {block.formulaLine}
                </code>
                {hasSteps && isOpen && (
                  <pre
                    data-testid="recipe-plainspeak-steps"
                    className="num mt-1 whitespace-pre-wrap text-xs font-[var(--font-mono)] font-mono text-[var(--on-surface-muted)] overflow-x-auto"
                  >
                    {block.stepLines.map((l) => `    ${l}`).join('\n')}
                  </pre>
                )}
              </div>
            </div>
          );
        })}
      </div>
    </div>
  );
}

/**
 * Recipe depth-1 decision: the derived prep sentence, with an inline editable
 * formula span. Committing the formula goes through `updateRecipe` (the same
 * setter the recipe builder uses) and only when it parses (CT-1). When the sentence
 * cannot be derived honestly, we render the per-recipe code (formula up-front,
 * steps collapsed) instead of a fabricated sentence.
 */
