/**
 * Consensus across ok methods: how many methods kept each candidate column.
 * The vote threshold never changes the run output. It filters the table and
 * is the rule a pooled "Apply" uses, so it lives in the page store. It starts
 * at a majority of the voting methods and returns there when another group is
 * viewed.
 */

import { Fragment } from 'react';
import { SafePlot } from '../../components/charts/SafePlot';
import { useContainerWidth } from '../../hooks/useContainerWidth';
import { useFeatureSelectionStore, useViewResult } from './featureSelectionStore';
import {
  barPlotWidth,
  fitAxisLabels,
  fitAxisTitle,
  isVotingResult,
  labelCharBudget,
  plural,
  resolveMinVotes,
} from './helpers';
import { StabilityHeatmap } from './SelectionCharts';

const PLOT_CONFIG = { displayModeBar: false, responsive: true } as const;

export function ConsensusPanel() {
  const runResult = useViewResult();
  const storedMinVotes = useFeatureSelectionStore((s) => s.minVotes);
  const setMinVotes = useFeatureSelectionStore((s) => s.setMinVotes);
  const { ref: chartRef, width: chartWidth } = useContainerWidth<HTMLDivElement>();

  if (!runResult) return null;

  const okCount = runResult.results.filter(isVotingResult).length;
  if (okCount === 0) {
    return (
      <p className="text-sm text-[var(--text-muted)]">
        No method finished with status ok and made a selection (methods that fell back to keeping
        every column cast no vote), so there is no consensus to show.
      </p>
    );
  }

  const rows = runResult.consensus;
  // Not chosen: a majority. A threshold above this result's method count reads as all of them.
  const minVotes = resolveMinVotes(storedMinVotes, okCount);
  const visible = rows.filter((r) => r.n_kept >= minVotes);
  const maxVotes = Math.max(okCount, 1);
  const stability = runResult.stability ?? [];
  const foldCount = Math.max(0, ...stability.map((r) => r.n_folds));
  // Reversed so the highest-vote column sits at the top of the chart.
  const barRows = [...rows].reverse();
  const barLabels = fitAxisLabels(
    barRows.map((r) => r.column),
    labelCharBudget(chartWidth, 0.45),
  );
  // Set on the plot element too: Plotly's resize drops layout.height and then
  // reads the element's height, which is 0 in this auto-height card.
  const barHeight = Math.min(560, Math.max(200, rows.length * 22 + 80));
  // Plotly centres the axis title on the plot area; a narrow chart gets the short form.
  const barTitle = fitAxisTitle('methods keeping column', barPlotWidth(chartWidth, barLabels.px), 'methods');

  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-center gap-3 text-sm text-[var(--text-secondary)]">
        <label htmlFor="fs-min-votes" className="text-xs uppercase tracking-wide text-[var(--text-muted)]">
          Kept by at least
        </label>
        <select
          id="fs-min-votes"
          value={minVotes}
          onChange={(e) => setMinVotes(Number(e.target.value))}
          className="rounded-md border border-[var(--border-primary)] bg-[var(--bg-primary)] px-2 py-1 text-xs text-[var(--text-primary)]"
        >
          {Array.from({ length: maxVotes }, (_, i) => i + 1).map((n) => (
            <option key={n} value={n}>
              {n} of {okCount} method{okCount === 1 ? '' : 's'}
            </option>
          ))}
        </select>
        <span className="text-xs">
          {visible.length} of {plural(rows.length, 'column')}
        </span>
      </div>

      {rows.length > 0 && (
        <div ref={chartRef} className="min-w-0" data-testid="fs-consensus-chart">
          <SafePlot
            data={[
              {
                type: 'bar',
                orientation: 'h',
                x: barRows.map((r) => r.n_kept),
                y: barRows.map((r) => r.column),
                customdata: barRows.map((r) => r.kept_by.join(', ') || 'none'),
                hovertemplate: '%{y}: kept by %{x} of ' + okCount + '<br>%{customdata}<extra></extra>',
              },
            ]}
            layout={{
              margin: { l: 10, r: 10, t: 10, b: 30 },
              height: barHeight,
              // automargin grows the bottom margin so the title sits below the tick labels.
              xaxis: { title: { text: barTitle }, range: [0, okCount], dtick: 1, automargin: true },
              yaxis: { automargin: true, ...barLabels.axis },
            }}
            config={PLOT_CONFIG}
            style={{ width: '100%', height: barHeight }}
            useResizeHandler
          />
        </div>
      )}

      {/*
        Below 640px a three-column table leaves the method list a sliver, so each
        row stacks: column name and votes on the first line, the methods that
        kept it across the full width underneath. The header row is hidden there
        and the two values carry their own labels.
      */}
      <div className="overflow-x-auto rounded-lg border border-[var(--border-primary)]">
        <table data-testid="fs-consensus-table" className="min-w-full text-left text-xs max-sm:block">
          <thead className="bg-[var(--bg-tertiary)] text-[var(--text-secondary)] max-sm:hidden">
            <tr>
              <th className="px-3 py-2 font-medium">Column</th>
              <th className="px-3 py-2 font-medium text-right">Votes</th>
              <th className="whitespace-nowrap px-3 py-2 font-medium">Kept by</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-[var(--border-primary)] text-[var(--text-secondary)] max-sm:block">
            {visible.map((r) => (
              <tr key={r.column} className="max-sm:grid max-sm:grid-cols-[minmax(0,1fr)_auto]">
                <td className="px-3 py-1.5 font-medium text-[var(--text-primary)]">
                  <span className="inline-block min-w-[8rem] [overflow-wrap:anywhere]">{r.column}</span>
                </td>
                <td className="whitespace-nowrap px-3 py-1.5 text-right">
                  {r.n_kept} / {r.n_methods}
                  <span className="sm:hidden"> votes</span>
                </td>
                <td className="px-3 py-1.5 max-sm:col-span-2 max-sm:pt-0">
                  <span className="text-[var(--text-muted)] sm:hidden">Kept by: </span>
                  {/* A method name moves to the next line whole; it only breaks when it alone is wider than the cell. */}
                  {r.kept_by.length > 0
                    ? r.kept_by.map((method, i) => (
                        <Fragment key={method}>
                          {i > 0 ? ' ' : ''}
                          <span className="inline-block max-w-full [overflow-wrap:anywhere]">
                            {method}
                            {i < r.kept_by.length - 1 ? ',' : ''}
                          </span>
                        </Fragment>
                      ))
                    : '-'}
                </td>
              </tr>
            ))}
            {visible.length === 0 && (
              <tr className="max-sm:block">
                <td colSpan={3} className="px-3 py-3 text-center text-[var(--text-muted)] max-sm:block">
                  No column meets this threshold.
                </td>
              </tr>
            )}
          </tbody>
        </table>
      </div>

      {stability.length > 0 && (
        <section className="space-y-1">
          <h3 className="text-sm font-semibold text-[var(--text-primary)]">Fold stability</h3>
          <p className="text-xs text-[var(--text-muted)]">
            Share of {foldCount} folds (contiguous blocks, one left out per fold) in which each method kept
            the column.
          </p>
          <StabilityHeatmap stability={stability} candidates={rows.map((r) => r.column)} />
        </section>
      )}
    </div>
  );
}

export default ConsensusPanel;
