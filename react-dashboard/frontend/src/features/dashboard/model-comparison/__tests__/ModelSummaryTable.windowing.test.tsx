/**
 * Row-windowing perf regression for <ModelSummaryTable> (perf opt: virtualize
 * the hundreds-of-row comparison table via useVirtualScroll instead of
 * rendering every row).
 *
 * Distinct from the sibling virtualization spec — this one proves the headline
 * perf contract directly with a >= 300 real-typed model list:
 *
 *   1. A 300-row table mounts only a SMALL visible window of data rows into the
 *      DOM (windowing is active), never all 300.
 *   2. The total row count stays user-visible via the "Showing N of M rows"
 *      footer (so windowing never hides how many rows exist).
 *   3. A small list (<= threshold) renders every row and shows a plain count
 *      (no windowing overhead below the threshold).
 *
 * jsdom does not run layout (scrollTop stays 0), so the window is the
 * deterministic top slice (start index 0 + overscan).
 */
import { describe, it, expect } from 'vitest';
import { render, screen, within } from '@testing-library/react';
import '@testing-library/jest-dom';
import { ModelSummaryTable } from '../ModelSummaryTable';
import type { RankedModel } from '../../../../types/modelResults';

function mkModel(i: number): RankedModel {
  return {
    model_id: `model_${String(i).padStart(4, '0')}`,
    model: 'rand_forest',
    wflow_id: `wf_${i}`,
    rank: i + 1,
    rank_score: 1 - i / 10000, // strictly decreasing → stable rank order
    test_rmse: 10 + i,
    test_mae: 5 + i,
    test_smape: 3,
    test_mape: 4,
    test_rsq: 0.9 - i / 10000,
  };
}

function makeModels(n: number): RankedModel[] {
  return Array.from({ length: n }, (_, i) => mkModel(i));
}

function renderTable(models: RankedModel[]) {
  return render(
    <ModelSummaryTable
      modelStats={models}
      showTrainMetrics={false}
      showFormula={false}
      showDiagnostics={false}
      showCVMetrics={false}
      selectedModels={[]}
      onSelectModel={() => {}}
      isDark={false}
      searchQuery=""
    />,
  );
}

/** Count rendered DATA rows (those carrying a 4-digit model_id cell). */
function countDataRows(): number {
  return screen
    .getAllByRole('row')
    .filter((row) => within(row).queryByText(/^model_\d{4}$/) !== null).length;
}

describe('ModelSummaryTable windowing (>= 300 rows)', () => {
  it('mounts only a small window of DOM rows for a 300-row list', () => {
    const models = makeModels(300);
    renderTable(models);

    const dataRows = countDataRows();
    expect(dataRows).toBeGreaterThan(0);
    // A windowed table mounts only the visible slice + overscan — a small,
    // bounded number, NEVER all 300. Generous ceiling to stay overscan-agnostic.
    expect(dataRows).toBeLessThan(80);
    expect(dataRows).toBeLessThan(models.length);
  });

  it('keeps the full 300-row count visible in the "Showing N of M" footer', () => {
    renderTable(makeModels(300));
    const footer = screen.getByText(/Showing \d+ of 300 rows/);
    expect(footer).toBeInTheDocument();
    // The shown window count is smaller than the full count (windowed, not all).
    const m = footer.textContent?.match(/Showing (\d+) of 300 rows/);
    expect(m).not.toBeNull();
    const shown = Number(m![1]);
    expect(shown).toBeGreaterThan(0);
    expect(shown).toBeLessThan(300);
  });

  it('renders every row (no windowing) for a small list below the threshold', () => {
    renderTable(makeModels(12));
    expect(countDataRows()).toBe(12);
    // Below threshold: a plain row count, not the windowed "Showing N of M".
    expect(screen.getByText(/^12 rows$/)).toBeInTheDocument();
    expect(screen.queryByText(/Showing \d+ of/)).toBeNull();
  });
});
