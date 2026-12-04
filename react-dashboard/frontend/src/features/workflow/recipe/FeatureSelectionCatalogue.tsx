import { useState } from 'react';
import { ListFilter } from 'lucide-react';
import {
  getFeatureSelectionCatalogue,
  type FeatureSelectionCatalogueRow,
} from '../../../api/featureSelectionCatalogue';
import { getStepDefinition } from '../../../data/recipeSteps';

/**
 * Browse the review catalogue and insert a step the studio already knows.
 */
export function FeatureSelectionCatalogue({ onInsert }: { onInsert: (type: string) => void }) {
  const [open, setOpen] = useState(false);
  const [rows, setRows] = useState<FeatureSelectionCatalogueRow[] | null>(null);
  const [query, setQuery] = useState('');
  const [error, setError] = useState<string | null>(null);

  const show = () => {
    setOpen((current) => !current);
    if (rows || error) return;
    getFeatureSelectionCatalogue()
      .then((loaded) => {
        setRows(loaded);
        setError(null);
      })
      .catch((err: unknown) => {
        setError(err instanceof Error ? err.message : 'Catalogue unavailable');
      });
  };

  const needle = query.trim().toLowerCase();
  const visible = (rows ?? []).filter((row) => {
    if (!needle) return true;
    return (
      row.step.toLowerCase().includes(needle) ||
      row.role.toLowerCase().includes(needle) ||
      row.group.toLowerCase().includes(needle)
    );
  });

  return (
    <div className="rounded-lg border border-[var(--border-secondary)] p-2">
      <button
        type="button"
        onClick={show}
        aria-expanded={open}
        className="inline-flex items-center gap-1.5 text-xs font-medium text-[var(--accent-text)]"
      >
        <ListFilter className="h-3.5 w-3.5" aria-hidden="true" />
        Feature-selection catalogue
      </button>
      {open && (
        <div className="mt-2 space-y-2" data-testid="feature-selection-catalogue">
          <input
            type="search"
            value={query}
            onChange={(event) => setQuery(event.target.value)}
            placeholder="Filter by step, role, or group"
            aria-label="Filter feature-selection catalogue"
            className="w-full rounded-md border border-[var(--border-secondary)] bg-[var(--bg-tertiary)] px-2 py-1.5 text-xs"
          />
          {error && <p className="text-xs text-[var(--warning-text)]">{error}</p>}
          {!rows && !error && <p className="text-xs text-[var(--text-muted)]">Loading catalogue…</p>}
          {rows && (
            <ul className="max-h-48 space-y-1 overflow-y-auto">
              {visible.map((row) => {
                const definition = getStepDefinition(row.step);
                const disabled = !definition || definition.disabled === true;
                return (
                  <li key={row.step} className="flex items-start justify-between gap-2 text-xs">
                    <span>
                      <span className="font-mono text-[var(--text-primary)]">{row.step}</span>
                      <span className="mt-0.5 block text-[var(--text-muted)]">{row.role}</span>
                    </span>
                    <button
                      type="button"
                      disabled={disabled}
                      onClick={() => onInsert(row.step)}
                      className="shrink-0 rounded-md border border-[var(--border-secondary)] px-2 py-1 disabled:cursor-not-allowed disabled:opacity-50"
                      aria-label={`Add ${row.step}`}
                    >
                      Add
                    </button>
                  </li>
                );
              })}
            </ul>
          )}
        </div>
      )}
    </div>
  );
}
