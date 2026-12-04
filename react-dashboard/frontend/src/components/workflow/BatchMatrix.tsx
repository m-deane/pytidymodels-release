/**
 * BatchMatrix (P2-6 · GRAFT-BATCH-MATRIX) — the matrix face of `mode:'cross'`.
 *
 * A live `recipes × models` grid that makes the buried WorkflowSet cross-product
 * (CT-3) a visible, spatial object: a column per model, a row per recipe, one
 * cell per recipe×model pairing, each showing its own fit count.
 *
 * It is a PURE VIEW over `recipes` / `models` / `workflowSetConfig.mode`. It owns
 * NO local config state, so:
 *   - In `mode:'cross'`, every recipe×model cell is active iff its MODEL is
 *     enabled. Toggling a cell flips that model's `enabled` flag through the
 *     EXISTING `updateModel` setter (the only per-entity on/off that exists) —
 *     never a second write path. A cell toggle thus adds/removes that model's
 *     column of pairings.
 *   - In `mode:'individual'`, recipes pair with models by index, so only the
 *     diagonal (recipe[i] × model[i]) is active; off-diagonal cells render
 *     inactive and are not toggleable (individual mode has no per-cell on/off).
 *
 * Because the only writes are through `updateModel` / `setWorkflowSetConfig`,
 * OPENING then CLOSING the matrix without touching a cell leaves the config
 * byte-identical — there is no hidden matrix state to reconcile.
 *
 * Tokens only; dense/institutional; `tabular-nums` (.num) on every fit count.
 */

import { useWorkflowStore } from '../../store/workflowStore';
import { PairingControl } from '../../features/workflow/builder/WorkflowSetConfiguration';

/**
 * Per-model grid multiplier, mirroring the store's getCappedFitInfo logic:
 * gridSize^(#tunable params), clamped to maxGridSize only when that limit is
 * enforced (a warn-only limit does not truncate the grid); else 1.
 */
function gridForModel(
  tunableCount: number,
  tuningGridSize: number,
  maxGridSize: number,
  enforceMaxGridSize: boolean,
): number {
  if (tunableCount <= 0) return 1;
  const raw = Math.pow(tuningGridSize, tunableCount);
  return enforceMaxGridSize && maxGridSize > 0 ? Math.min(raw, maxGridSize) : raw;
}

export function BatchMatrix() {
  const { recipes, models, workflowSetConfig, updateModel } = useWorkflowStore();
  const mode = workflowSetConfig.mode;
  const { cvFolds, tuningGridSize, maxGridSize, enforceMaxGridSize } = workflowSetConfig;

  // The grid is degenerate (a single workflow) below 1 recipe / 1 model — show
  // a hint rather than a 1×1 box pretending to be a comparison matrix.
  if (recipes.length === 0 || models.length === 0) {
    return (
      <p className="text-xs text-[var(--on-surface-muted)]">
        Add at least one recipe and one model to compare preprocessing strategies.
      </p>
    );
  }

  // A cell (rowIdx recipe × colIdx model) is "active" — i.e. it is a pairing
  // that will actually run — per the WorkflowSet mode:
  //   cross      → active iff the model is enabled (recipes all participate)
  //   individual → active iff on the diagonal (paired by index)
  const isCellActive = (rowIdx: number, colIdx: number): boolean => {
    if (mode === 'individual') return rowIdx === colIdx;
    return models[colIdx]?.enabled === true;
  };

  // In individual mode, off-diagonal cells are structurally inactive and not
  // toggleable. In cross mode, every cell maps to the model's enabled flag.
  const isCellToggleable = (): boolean => mode !== 'individual';

  const toggleCell = (colIdx: number) => {
    if (!isCellToggleable()) return;
    const model = models[colIdx];
    if (!model) return;
    // 1:1 to the existing setter — flip the model column's participation.
    updateModel(model.id, { enabled: !model.enabled });
  };

  const cellFits = (colIdx: number): number => {
    const model = models[colIdx];
    if (!model) return 0;
    const tunable = model.params.filter((p) => p.tune).length;
    return gridForModel(tunable, tuningGridSize, maxGridSize, !!enforceMaxGridSize) * cvFolds;
  };

  // Total active pairings → headline fit count (Σ active cells' fits).
  let activePairs = 0;
  let totalFits = 0;
  for (let r = 0; r < recipes.length; r++) {
    for (let c = 0; c < models.length; c++) {
      if (isCellActive(r, c)) {
        activePairs += 1;
        totalFits += cellFits(c);
      }
    }
  }

  return (
    <div className="space-y-3" data-testid="batch-matrix">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="text-xs text-[var(--on-surface-muted)]">
          <span className="num tabular-nums">{recipes.length}</span> recipe
          {recipes.length !== 1 ? 's' : ''} ×{' '}
          <span className="num tabular-nums">{models.length}</span> model
          {models.length !== 1 ? 's' : ''} →{' '}
          <span className="num tabular-nums text-[var(--on-surface)]">{activePairs}</span> pairing
          {activePairs !== 1 ? 's' : ''},{' '}
          <span className="num tabular-nums text-[var(--on-surface)]">
            {totalFits.toLocaleString()}
          </span>{' '}
          fits
        </div>
        {/* The matrix IS the cross-product surface; let the user flip the
            WorkflowSet mode here (maps 1:1 to setWorkflowSetConfig). */}
        <label className="inline-flex items-center gap-2 text-xs text-[var(--on-surface-muted)]">
          <span>Pairing</span>
          <PairingControl className="w-56" />
        </label>
      </div>

      <div className="overflow-x-auto">
        <table className="border-collapse text-xs">
          <thead>
            <tr>
              <th className="p-2 text-left font-medium text-[var(--on-surface-muted)] border-b border-[var(--border)]">
                Recipe \ Model
              </th>
              {models.map((m) => (
                <th
                  key={m.id}
                  className="p-2 text-left font-medium text-[var(--on-surface)] border-b border-[var(--border)] whitespace-nowrap"
                >
                  {m.name}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {recipes.map((recipe, rowIdx) => (
              <tr key={recipe.id}>
                <td className="p-2 font-medium text-[var(--on-surface)] border-b border-[var(--border)] whitespace-nowrap">
                  {recipe.name}
                </td>
                {models.map((model, colIdx) => {
                  const active = isCellActive(rowIdx, colIdx);
                  const toggleable = isCellToggleable();
                  const fits = active ? cellFits(colIdx) : 0;
                  return (
                    <td
                      key={model.id}
                      className="p-1 border-b border-[var(--border)]"
                    >
                      <button
                        type="button"
                        onClick={() => toggleCell(colIdx)}
                        disabled={!toggleable}
                        aria-pressed={active}
                        aria-label={`${recipe.name} × ${model.name} ${active ? 'active' : 'inactive'}`}
                        title={
                          toggleable
                            ? active
                              ? 'Active pairing — click to drop this model'
                              : 'Inactive — click to include this model'
                            : 'Individual mode pairs by index (diagonal only)'
                        }
                        className={[
                          'w-full min-w-[5.5rem] px-2 py-1.5 rounded text-left transition-colors duration-[var(--motion-fast)] ease-[var(--ease-standard)]',
                          active
                            ? 'bg-[color-mix(in_srgb,var(--primary)_12%,transparent)] text-[var(--accent-text)] border border-[color-mix(in_srgb,var(--primary)_30%,transparent)]'
                            : 'bg-[var(--surface-2)] text-[var(--on-surface-muted)] border border-[var(--border)]',
                          toggleable ? 'cursor-pointer hover:border-[var(--ring)]' : 'cursor-default',
                        ].join(' ')}
                      >
                        {active ? (
                          <span className="num tabular-nums">{fits.toLocaleString()} fits</span>
                        ) : (
                          <span className="text-[var(--muted)]">—</span>
                        )}
                      </button>
                    </td>
                  );
                })}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}

BatchMatrix.displayName = 'BatchMatrix';
