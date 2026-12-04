/**
 * Views of a per-group run.
 *
 * GroupViewPicker picks the group the per-method table, score charts and
 * consensus show. AcrossGroupsPanel holds the group x feature matrix (cell =
 * methods that kept the feature in that group) and the cross-group consensus:
 * each feature's "kept in k of G groups", where a feature is kept in a group
 * when at least m of that group's voting methods kept it (a majority by
 * default; the user can pick m) and G counts the groups with at least one
 * voting method.
 */

import type { PerGroupRunResponse } from '../../api/featureSelection';
import { isPerGroupResult } from '../../api/featureSelection';
import { useCrossGroupK, useCrossGroupRows, useFeatureSelectionStore } from './featureSelectionStore';
import { crossGroupKept, groupFeatureMatrix, groupVoteThresholds, maxVotingMethods, plural } from './helpers';

const SELECT_CLASS =
  'rounded-md border border-[var(--border-primary)] bg-[var(--bg-primary)] px-2 py-1 text-xs text-[var(--text-primary)] focus:outline-none focus:ring-2 focus:ring-[var(--ring)]';

function usePerGroupResult(): PerGroupRunResponse | null {
  const runResult = useFeatureSelectionStore((s) => s.runResult);
  return isPerGroupResult(runResult) ? runResult : null;
}

function SkippedGroups({ result }: { result: PerGroupRunResponse }) {
  if (result.groups_skipped.length === 0) return null;
  return (
    <div data-testid="fs-groups-skipped" className="rounded-md border border-[var(--warning)] p-3 text-xs text-[var(--warning-text)]">
      <p className="font-medium">
        Skipped {result.groups_skipped.length} group{result.groups_skipped.length === 1 ? '' : 's'}:
      </p>
      <ul className="mt-1 space-y-0.5">
        {result.groups_skipped.map((g) => (
          <li key={g.group} className="[overflow-wrap:anywhere]">
            {g.group}: {g.reason}
          </li>
        ))}
      </ul>
    </div>
  );
}

export function GroupViewPicker() {
  const result = usePerGroupResult();
  const viewGroup = useFeatureSelectionStore((s) => s.viewGroup);
  const setViewGroup = useFeatureSelectionStore((s) => s.setViewGroup);
  if (!result) return null;
  return (
    <div className="mb-3 space-y-2">
      <div className="flex flex-wrap items-center gap-3 text-xs text-[var(--text-secondary)]">
        <span>
          Per group on <code>{result.group_column}</code>: {result.groups_run.length} group
          {result.groups_run.length === 1 ? '' : 's'} run, {result.groups_skipped.length} skipped
        </span>
        {result.groups.length > 0 && (
          <>
            <label htmlFor="fs-view-group" className="uppercase tracking-wide text-[var(--text-muted)]">
              Showing group
            </label>
            <select
              id="fs-view-group"
              data-testid="fs-view-group"
              value={viewGroup ?? result.groups[0].group}
              onChange={(e) => setViewGroup(e.target.value)}
              className={SELECT_CLASS}
            >
              {result.groups.map((g) => (
                <option key={g.group} value={g.group}>
                  {g.group} ({g.n_rows_used} rows)
                </option>
              ))}
            </select>
          </>
        )}
      </div>
      <SkippedGroups result={result} />
    </div>
  );
}

/** Value of the "majority" option of the per-group methods select. */
const MAJORITY = 'majority';

function GroupMatrix({ result }: { result: PerGroupRunResponse }) {
  const groupMinVotes = useFeatureSelectionStore((s) => s.groupMinVotes);
  const matrix = groupFeatureMatrix(result);
  const thresholds = groupVoteThresholds(result, groupMinVotes);
  return (
    <div className="overflow-x-auto rounded-lg border border-[var(--border-primary)]">
      <table data-testid="fs-group-matrix" className="min-w-full border-separate border-spacing-0 text-left text-xs">
        <thead className="text-[var(--text-secondary)]">
          <tr>
            {/* The feature names stay in view while the group columns scroll under them. */}
            <th
              scope="col"
              className="sticky left-0 z-10 min-w-[8rem] border-b border-[var(--border-primary)] bg-[var(--bg-tertiary)] px-3 py-2 font-medium sm:min-w-[16rem]"
            >
              Feature
            </th>
            {matrix.groups.map((g, j) => (
              <th
                key={g}
                scope="col"
                className="whitespace-nowrap border-b border-[var(--border-primary)] bg-[var(--bg-tertiary)] px-3 py-2 text-right font-medium"
              >
                {g}
                <span className="block font-normal">
                  of {matrix.okMethods[j]}, needs {thresholds[j]}
                </span>
              </th>
            ))}
          </tr>
        </thead>
        <tbody className="text-[var(--text-secondary)]">
          {matrix.columns.map((column, i) => (
            <tr key={column}>
              <th
                scope="row"
                className="sticky left-0 z-10 min-w-[8rem] border-b border-[var(--border-primary)] bg-[var(--bg-secondary)] px-3 py-1.5 text-left font-medium text-[var(--text-primary)] [overflow-wrap:anywhere] sm:min-w-[16rem] sm:whitespace-nowrap sm:[overflow-wrap:normal]"
              >
                {column}
              </th>
              {matrix.counts[i].map((count, j) => {
                const share = matrix.okMethods[j] > 0 ? count / matrix.okMethods[j] : 0;
                const keptHere = matrix.okMethods[j] > 0 && count >= thresholds[j];
                return (
                  <td
                    key={matrix.groups[j]}
                    data-kept-here={keptHere ? 'true' : 'false'}
                    className={`num border-b border-[var(--border-primary)] px-3 py-1.5 text-right ${
                      keptHere ? 'font-semibold text-[var(--text-primary)]' : 'text-[var(--text-muted)]'
                    }`}
                    style={{
                      backgroundColor: keptHere
                        ? `color-mix(in srgb, var(--primary) ${Math.round(15 + 45 * share)}%, transparent)`
                        : undefined,
                    }}
                  >
                    {count}
                  </td>
                );
              })}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

function CrossGroupTable({ result }: { result: PerGroupRunResponse }) {
  const setCrossGroupK = useFeatureSelectionStore((s) => s.setCrossGroupK);
  const groupMinVotes = useFeatureSelectionStore((s) => s.groupMinVotes);
  const setGroupMinVotes = useFeatureSelectionStore((s) => s.setGroupMinVotes);
  const k = useCrossGroupK(result);
  const rows = useCrossGroupRows(result);
  const nGroups = rows[0]?.n_groups ?? 0;
  const maxMethods = maxVotingMethods(result);
  const kept = new Set(crossGroupKept(rows, k));
  return (
    <div className="space-y-2">
      <div className="flex flex-wrap items-center gap-x-3 gap-y-2 text-xs text-[var(--text-secondary)]">
        <label htmlFor="fs-cross-m" className="uppercase tracking-wide text-[var(--text-muted)]">
          Kept by
        </label>
        <select
          id="fs-cross-m"
          data-testid="fs-cross-m"
          value={groupMinVotes === null ? MAJORITY : String(groupMinVotes)}
          onChange={(e) => setGroupMinVotes(e.target.value === MAJORITY ? null : Number(e.target.value))}
          className={SELECT_CLASS}
          disabled={maxMethods === 0}
        >
          <option value={MAJORITY}>a majority of each group&apos;s methods</option>
          {Array.from({ length: maxMethods }, (_, i) => i + 1).map((n) => (
            <option key={n} value={n}>
              at least {plural(n, 'method')} in a group
            </option>
          ))}
        </select>
        <label htmlFor="fs-cross-k" className="uppercase tracking-wide text-[var(--text-muted)]">
          in at least
        </label>
        <select
          id="fs-cross-k"
          data-testid="fs-cross-k"
          value={k}
          onChange={(e) => setCrossGroupK(Number(e.target.value))}
          className={SELECT_CLASS}
          disabled={nGroups === 0}
        >
          {Array.from({ length: Math.max(nGroups, 1) }, (_, i) => i + 1).map((n) => (
            <option key={n} value={n}>
              {n} of {nGroups} group{nGroups === 1 ? '' : 's'}
            </option>
          ))}
        </select>
        <span data-testid="fs-cross-summary">
          {kept.size} of {rows.length} features meet it
        </span>
      </div>
      <div className="overflow-x-auto rounded-lg border border-[var(--border-primary)]">
        <table data-testid="fs-cross-group-table" className="min-w-full text-left text-xs">
          <thead className="bg-[var(--bg-tertiary)] text-[var(--text-secondary)]">
            <tr>
              <th className="px-3 py-2 font-medium">Feature</th>
              <th className="px-3 py-2 text-right font-medium">Groups</th>
              <th className="px-3 py-2 font-medium">Kept in</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-[var(--border-primary)] text-[var(--text-secondary)]">
            {rows.map((row) => (
              <tr key={row.column} data-kept={kept.has(row.column) ? 'true' : 'false'}>
                <td className="px-3 py-1.5 font-medium text-[var(--text-primary)] [overflow-wrap:anywhere]">
                  {row.column}
                  {kept.has(row.column) && (
                    <span className="ml-2 rounded border border-[var(--success)] px-1.5 py-0.5 text-[0.625rem] font-semibold uppercase text-[var(--success-text)]">
                      Kept
                    </span>
                  )}
                </td>
                <td className="num whitespace-nowrap px-3 py-1.5 text-right">
                  {row.n_groups_kept} / {row.n_groups}
                </td>
                <td className="px-3 py-1.5 [overflow-wrap:anywhere]">{row.kept_in.join(', ') || '-'}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}

export function AcrossGroupsPanel() {
  const result = usePerGroupResult();
  if (!result) return null;
  if (result.groups.length === 0) {
    return <SkippedGroups result={result} />;
  }
  return (
    <div className="space-y-5">
      <section className="space-y-1">
        <h3 className="text-sm font-semibold text-[var(--text-primary)]">Methods keeping each feature, by group</h3>
        <p className="text-xs text-[var(--text-muted)]">
          Each cell counts the methods that kept the feature on that group&apos;s own rows, out of the methods
          that made a selection there. A filled, bold cell reaches the number that group needs (shown under its
          name), so the feature counts as kept in that group.
        </p>
        <GroupMatrix result={result} />
      </section>
      <section className="space-y-1">
        <h3 className="text-sm font-semibold text-[var(--text-primary)]">Cross-group consensus</h3>
        <p className="text-xs text-[var(--text-muted)]">
          A feature counts as kept in a group when enough of that group&apos;s methods kept it there: a majority
          by default (half of them, rounded up), or the number you choose, held to the methods the group has.
          Groups where no method made a selection are not counted.
        </p>
        <CrossGroupTable result={result} />
      </section>
    </div>
  );
}
