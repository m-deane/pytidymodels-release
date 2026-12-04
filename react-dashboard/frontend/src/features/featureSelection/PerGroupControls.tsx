/**
 * "Run per group" toggle, minimum rows per group and the group picker, shown
 * under the group column. Off (the default) keeps the pooled run. On, every
 * method runs on each picked group's own rows; groups below the minimum are
 * skipped, never pooled.
 */

import { useEffect } from 'react';
import { ApiError } from '../../api/client';
import { getFeatureSelectionGroups } from '../../api/featureSelection';
import { useFeatureSelectionStore } from './featureSelectionStore';
import { pooledGroupsNote } from './helpers';

const LABEL_CLASS = 'block text-xs font-medium uppercase tracking-wide text-[var(--text-muted)] mb-1';

const INPUT_CLASS =
  'w-28 rounded-md border border-[var(--border-primary)] bg-[var(--bg-primary)] px-2 py-1.5 text-sm text-[var(--text-primary)] focus:outline-none focus:ring-2 focus:ring-[var(--ring)]';

export function PerGroupControls() {
  const fileId = useFeatureSelectionStore((s) => s.fileId);
  const outcome = useFeatureSelectionStore((s) => s.outcome);
  const dateColumn = useFeatureSelectionStore((s) => s.dateColumn);
  const groupColumn = useFeatureSelectionStore((s) => s.groupColumn);
  const perGroup = useFeatureSelectionStore((s) => s.perGroup);
  const minGroupRows = useFeatureSelectionStore((s) => s.minGroupRows);
  const selectedGroups = useFeatureSelectionStore((s) => s.selectedGroups);
  const groupCounts = useFeatureSelectionStore((s) => s.groupCounts);
  const groupCountsError = useFeatureSelectionStore((s) => s.groupCountsError);
  const setPerGroup = useFeatureSelectionStore((s) => s.setPerGroup);
  const setMinGroupRows = useFeatureSelectionStore((s) => s.setMinGroupRows);
  const setSelectedGroups = useFeatureSelectionStore((s) => s.setSelectedGroups);
  const setGroupCounts = useFeatureSelectionStore((s) => s.setGroupCounts);
  const nGroups = useFeatureSelectionStore((s) => s.eda?.n_groups ?? null);
  const pooledNote = perGroup ? null : pooledGroupsNote(groupColumn, nGroups);

  // Usable rows per group, counted with the run's own row filters.
  useEffect(() => {
    if (!perGroup || !fileId || !groupColumn) return;
    let cancelled = false;
    getFeatureSelectionGroups(fileId, { groupColumn, outcome, dateColumn })
      .then((res) => {
        if (!cancelled) setGroupCounts(res.groups, null, res.max_tasks ?? null);
      })
      .catch((err: unknown) => {
        if (!cancelled) {
          setGroupCounts(null, err instanceof ApiError || err instanceof Error ? err.message : 'Request failed');
        }
      });
    return () => {
      cancelled = true;
    };
  }, [perGroup, fileId, groupColumn, outcome, dateColumn, setGroupCounts]);

  const picked = new Set(selectedGroups ?? (groupCounts ?? []).map((g) => g.group));

  const toggleGroup = (group: string) => {
    const all = (groupCounts ?? []).map((g) => g.group);
    const next = new Set(picked);
    if (next.has(group)) next.delete(group);
    else next.add(group);
    // Every group picked is stored as null, so the request runs all groups.
    setSelectedGroups(next.size === all.length ? null : all.filter((g) => next.has(g)));
  };

  return (
    <div className="space-y-3" data-testid="fs-per-group-controls">
      <label className="flex items-center gap-2 text-sm text-[var(--text-primary)]">
        <input
          type="checkbox"
          data-testid="fs-per-group-toggle"
          checked={perGroup}
          disabled={!groupColumn}
          onChange={(e) => setPerGroup(e.target.checked)}
          className="h-4 w-4"
        />
        Run per group
      </label>
      {!groupColumn && (
        <p className="text-xs text-[var(--text-muted)]">Choose a group column to run each group on its own rows.</p>
      )}
      {pooledNote && (
        <p data-testid="fs-pooled-note" className="text-xs text-[var(--warning-text)]">
          {pooledNote}
        </p>
      )}
      {perGroup && groupColumn && (
        <>
          <p className="text-xs text-[var(--text-muted)]">
            Each method runs on each group&apos;s own rows. Groups with fewer usable rows than the minimum are
            skipped; their rows are never pooled.
          </p>
          <div>
            <label className={LABEL_CLASS} htmlFor="fs-min-group-rows">
              Minimum rows per group
            </label>
            <input
              id="fs-min-group-rows"
              data-testid="fs-min-group-rows"
              type="number"
              min={1}
              step={1}
              value={minGroupRows}
              onChange={(e) => setMinGroupRows(e.target.value === '' ? 0 : Number(e.target.value))}
              className={INPUT_CLASS}
            />
          </div>
          <fieldset className="space-y-1">
            <legend className={LABEL_CLASS}>Groups</legend>
            {groupCountsError && <p className="text-xs text-[var(--destructive-text)]">{groupCountsError}</p>}
            {!groupCounts && !groupCountsError && <p className="text-xs text-[var(--text-muted)]">Loading groups...</p>}
            {groupCounts && (
              <>
                <div className="flex gap-3 text-xs">
                  <button
                    type="button"
                    onClick={() => setSelectedGroups(null)}
                    className="text-[var(--accent-text)] hover:underline"
                  >
                    All
                  </button>
                  <button
                    type="button"
                    onClick={() => setSelectedGroups([])}
                    className="text-[var(--accent-text)] hover:underline"
                  >
                    None
                  </button>
                </div>
                <ul
                  data-testid="fs-group-picker"
                  className="max-h-48 space-y-0.5 overflow-y-auto rounded-md border border-[var(--border-primary)] p-2"
                >
                  {groupCounts.map((g) => {
                    const tooSmall = g.n_rows < minGroupRows;
                    return (
                      <li key={g.group}>
                        <label className="flex items-center gap-2 text-xs text-[var(--text-secondary)]">
                          <input
                            type="checkbox"
                            checked={picked.has(g.group)}
                            onChange={() => toggleGroup(g.group)}
                            aria-label={`Group ${g.group}`}
                          />
                          <span className="min-w-0 flex-1 [overflow-wrap:anywhere] text-[var(--text-primary)]">
                            {g.group}
                          </span>
                          <span className={tooSmall ? 'text-[var(--warning-text)]' : ''}>
                            {g.n_rows} rows{tooSmall ? ', will be skipped' : ''}
                          </span>
                        </label>
                      </li>
                    );
                  })}
                </ul>
              </>
            )}
          </fieldset>
        </>
      )}
    </div>
  );
}

export default PerGroupControls;
