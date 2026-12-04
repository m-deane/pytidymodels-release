/**
 * RecipePreview — the shared "show the baked recipe data" modal (ENH-B12).
 *
 * The classic RecipeManager (UnifiedWorkflowBuilder.tsx) defined the
 * `RecipePreviewModal` INLINE. It is extracted here so the new RecipeStudio can
 * offer the SAME data preview without reaching into the monolith (which would
 * form an import cycle — the builder consumes these leaves too).
 *
 * The bake FETCH path + its types live in the sibling `./recipeBake` module
 * (split out so this file only exports a component — react-refresh requirement).
 * The bake types are re-exported here for back-compat with existing importers.
 */
import { Modal } from '../../../components/ui/Modal';
import { Badge } from '../../../components/ui/Badge';
import type { BakePreviewData } from './recipeBake';

export interface RecipePreviewModalProps {
  isOpen: boolean;
  onClose: () => void;
  data: BakePreviewData | null;
}

export function RecipePreviewModal({
  isOpen,
  onClose,
  data,
}: RecipePreviewModalProps): React.JSX.Element | null {
  if (!data) return null;

  const newColumns = data.columns.filter((c) => !data.original_columns.includes(c));
  const rowDiff = data.row_count_before - data.row_count_after;

  // The backend bakes only the first BAKE_SOURCE_ROW_CAP rows of the dataset
  // (api/routes/recipes.py: `data_subset = df.head(500)`), for preview speed.
  // row_count_before/after both describe that CAPPED sample -- not the true
  // dataset. Previously the modal presented row_count_before as if it were
  // the dataset's real row count, which is flatly wrong for any dataset
  // larger than the cap (e.g. "Rows: 500 -> 480" reads as "this dataset has
  // 500 rows" when it might have 50,000).
  const BAKE_SOURCE_ROW_CAP = 500;
  const isSampled = data.row_count_before >= BAKE_SOURCE_ROW_CAP;

  return (
    <Modal isOpen={isOpen} onClose={onClose} title="Recipe Preview (Baked Data)" size="xl">
      <div className="space-y-4">
        {/* Row count info */}
        <div className="flex items-center gap-2 text-sm text-[var(--text-secondary)]">
          <span>
            Rows: {data.row_count_before} &rarr; {data.row_count_after}
          </span>
          {rowDiff > 0 && (
            <Badge variant="warning" size="sm">
              {rowDiff} removed{data.removed_by ? ` by ${data.removed_by}` : ''}
            </Badge>
          )}
          {isSampled && (
            <span title="The preview bakes only the first 500 rows of the dataset for speed -- these counts are NOT the full dataset's row count.">
              <Badge variant="info" size="sm">
                sampled: first {BAKE_SOURCE_ROW_CAP} rows only
              </Badge>
            </span>
          )}
        </div>

        {/* Steps the preview could not apply. Without this the preview silently
            omits them — a recipe built on step_select_* would look as though the
            selector kept every column. */}
        {data.unsupported_steps && data.unsupported_steps.length > 0 && (
          <div
            role="status"
            data-testid="bake-unsupported-steps"
            className="rounded-lg border border-[var(--border-secondary)] bg-[var(--surface-2)] px-3 py-2 text-xs text-[var(--text-secondary)]"
          >
            <strong className="text-[var(--on-surface)]">Not applied in this preview:</strong>{' '}
            {data.unsupported_steps.join(', ')}
            <div className="mt-1">
              These steps run normally when you execute the workflow — the preview just cannot
              simulate them, so the columns below do <strong>not</strong> reflect their effect.
            </div>
          </div>
        )}

        {/* Columns the recipe dropped, attributed to the step responsible. */}
        {data.dropped_columns && data.dropped_columns.length > 0 && (
          <div
            data-testid="bake-dropped-columns"
            className="rounded-lg border border-[var(--border-secondary)] bg-[var(--surface-2)] px-3 py-2 text-xs text-[var(--text-secondary)]"
          >
            <strong className="text-[var(--on-surface)]">
              {data.dropped_columns.length} column
              {data.dropped_columns.length === 1 ? '' : 's'} dropped:
            </strong>{' '}
            {data.dropped_columns.map((c) => `${c.name} (by ${c.dropped_by})`).join(', ')}
          </div>
        )}

        {/* Data table */}
        <div className="overflow-x-auto max-h-[400px] overflow-y-auto border border-[var(--border-secondary)] rounded-lg">
          <table className="w-full text-xs">
            <thead className="sticky top-0 bg-[var(--bg-secondary)] z-10">
              <tr>
                {data.columns.map((col) => (
                  <th
                    key={col}
                    className="px-3 py-2 text-left font-medium text-[var(--text-primary)] border-b border-[var(--border-secondary)] whitespace-nowrap"
                  >
                    <span>{col}</span>
                    {newColumns.includes(col) && (
                      <span className="ml-1.5 inline-flex items-center px-1.5 py-0.5 rounded text-xs font-semibold bg-[color-mix(in_srgb,var(--success)_20%,transparent)] text-[var(--success-text)]">
                        NEW
                      </span>
                    )}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {data.rows.map((row, i) => (
                <tr
                  key={i}
                  className={i % 2 === 0 ? 'bg-[var(--bg-primary)]' : 'bg-[var(--bg-tertiary)]'}
                >
                  {data.columns.map((col) => (
                    <td
                      key={col}
                      className="px-3 py-1.5 text-[var(--text-secondary)] whitespace-nowrap border-b border-[var(--border-secondary)]"
                    >
                      {row[col] != null ? (
                        String(row[col])
                      ) : (
                        <span className="text-[var(--text-muted)] italic">NA</span>
                      )}
                    </td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
        </div>

        {/* Legend */}
        <div className="flex items-center gap-4 text-xs text-[var(--text-muted)]">
          <span className="flex items-center gap-1">
            <span className="inline-flex items-center px-1.5 py-0.5 rounded text-xs font-semibold bg-[color-mix(in_srgb,var(--success)_20%,transparent)] text-[var(--success-text)]">
              NEW
            </span>
            Column created by recipe
          </span>
          <span>
            Showing first {data.rows.length} of {data.row_count_after} rows
            {isSampled ? ` (from a ${BAKE_SOURCE_ROW_CAP}-row sample of the dataset, not the full dataset)` : ''}
          </span>
        </div>
      </div>
    </Modal>
  );
}
