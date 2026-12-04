/**
 * The Python for one recipe, written by the same generator as the builder's
 * Code pane (`generateRecipe`), with copy and download.
 */
import { useMemo, useState } from 'react';
import { Copy, Download } from 'lucide-react';
import type { RecipeConfig } from '../../store/workflowStore';
import { recipeScript } from './recipeCode';

export interface RecipeCodePaneProps {
  recipe: RecipeConfig | undefined;
  dateColumn?: string | null;
  groupColumn?: string | null;
}

const BUTTON =
  'shell-hit inline-flex items-center gap-1.5 rounded-md border border-[var(--border-primary)] bg-[var(--bg-primary)] px-2.5 py-1.5 text-xs font-medium text-[var(--text-primary)] hover:bg-[var(--bg-hover)] focus:outline-none focus-visible:ring-2 focus-visible:ring-[var(--ring)] disabled:cursor-not-allowed disabled:opacity-50';

function scriptFileName(name: string): string {
  const stem = name.trim().toLowerCase().replace(/[^a-z0-9]+/g, '_').replace(/^_+|_+$/g, '');
  return `${stem || 'recipe'}.py`;
}

export function RecipeCodePane({
  recipe,
  dateColumn,
  groupColumn,
}: RecipeCodePaneProps): React.JSX.Element {
  const [feedback, setFeedback] = useState<{ ok: boolean; text: string } | null>(null);
  const code = useMemo(
    () => (recipe ? recipeScript(recipe, { dateColumn, groupColumn }) : ''),
    [recipe, dateColumn, groupColumn],
  );

  const copy = async (): Promise<void> => {
    try {
      await navigator.clipboard.writeText(code);
      setFeedback({ ok: true, text: 'Code copied to the clipboard.' });
    } catch {
      setFeedback({ ok: false, text: 'The clipboard is not available here. Select the code and copy it.' });
    }
  };

  const download = (): void => {
    if (!recipe) return;
    const url = URL.createObjectURL(new Blob([code], { type: 'text/x-python' }));
    const anchor = document.createElement('a');
    anchor.href = url;
    anchor.download = scriptFileName(recipe.name);
    document.body.appendChild(anchor);
    anchor.click();
    anchor.remove();
    URL.revokeObjectURL(url);
    setFeedback({ ok: true, text: `Downloaded ${anchor.download}.` });
  };

  return (
    <div className="space-y-2">
      <div className="flex flex-wrap items-center gap-2">
        <button
          type="button"
          data-testid="recipes-code-copy"
          onClick={() => void copy()}
          disabled={!recipe}
          className={BUTTON}
        >
          <Copy className="h-3.5 w-3.5" aria-hidden="true" />
          Copy code
        </button>
        <button
          type="button"
          data-testid="recipes-code-download"
          onClick={download}
          disabled={!recipe}
          className={BUTTON}
        >
          <Download className="h-3.5 w-3.5" aria-hidden="true" />
          Download .py
        </button>
        <p
          role="status"
          className={
            feedback && !feedback.ok
              ? 'min-w-0 text-xs text-[var(--destructive-text)]'
              : 'min-w-0 text-xs text-[var(--text-muted)]'
          }
        >
          {feedback?.text ?? ''}
        </p>
      </div>
      <pre
        data-testid="recipes-code"
        tabIndex={0}
        aria-label={recipe ? `Python code for ${recipe.name}` : 'Python code'}
        className="max-h-96 overflow-auto rounded-md border border-[var(--border-primary)] bg-[var(--bg-primary)] p-3 font-mono text-xs leading-relaxed text-[var(--text-primary)] focus:outline-none focus-visible:ring-2 focus-visible:ring-[var(--ring)]"
      >
        <code>{code || '# No recipe selected'}</code>
      </pre>
    </div>
  );
}
