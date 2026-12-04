/**
 * Row-virtualization regression for ModelSummaryTable.
 *
 * The table now windows its rows via the shared useVirtualScroll hook instead
 * of slicing a page. The guarantees verified here:
 *
 *   1. A large list (> VIRTUALIZE_THRESHOLD) mounts only a small visible window
 *      of data rows — NOT every row — so a 200-500 row table stays responsive.
 *   2. The total row count stays user-visible via the "Showing N of M" footer.
 *   3. A small list (<= threshold) renders every row (no windowing overhead).
 *   4. Sorting still reorders the rendered window (first visible row changes).
 *
 * jsdom does not run layout, so scrollTop stays 0: the window is the top slice
 * (start index 0 + overscan), which is deterministic and exactly what we assert.
 */

import { describe, it, expect } from 'vitest';
import { render, screen, fireEvent, within } from '@testing-library/react';
import '@testing-library/jest-dom';
import { ModelSummaryTable } from '../ModelSummaryTable';
import type { RankedModel } from '../../../../types/modelResults';

function mkModel(i: number): RankedModel {
  return {
    model_id: `model_${String(i).padStart(3, '0')}`,
    model: 'linear_reg',
    wflow_id: `wf_${i}`,
    rank: i + 1,
    rank_score: 1 - i / 1000, // strictly decreasing so rank order is stable
    test_rmse: 10 + i, // strictly increasing → unique ordering for sort test
    test_mae: 5 + i,
    test_smape: 3,
    test_rsq: 0.9 - i / 1000,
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
    />
  );
}

/** Count rendered DATA rows (those carrying a model_id cell), ignoring spacers. */
function countDataRows(): number {
  // Each data row contains a monospace model_id span we tagged via title.
  return screen.getAllByRole('row').filter((row) =>
    within(row).queryByText(/^model_\d{3}$/) !== null
  ).length;
}

describe('ModelSummaryTable virtualization', () => {
  it('mounts rank cards and a portrait display override', () => {
    const { container } = renderTable(makeModels(3));
    expect(container.querySelector('.rank-cards')).not.toBeNull();
    expect(container.querySelector('.rank-table')).not.toBeNull();
    const css = container.querySelector('style')?.textContent ?? '';
    expect(css).toMatch(/orientation:\s*portrait/);
    expect(css).toMatch(/\.rank-cards/);
    expect(css).toMatch(/\.rank-table/);
  });

  it('windows a large list: renders far fewer DOM rows than the data length', () => {
    const models = makeModels(200);
    renderTable(models);

    const dataRows = countDataRows();
    // With a 560px viewport / 56px rows + overscan, the window is ~26 rows.
    // The exact count depends on overscan; assert it is a small window, never 200.
    expect(dataRows).toBeGreaterThan(0);
    expect(dataRows).toBeLessThan(60);
    expect(dataRows).toBeLessThan(models.length);
  });

  it('keeps the full row count user-visible in the footer', () => {
    renderTable(makeModels(200));
    // "Showing N of 200 rows" affordance.
    expect(screen.getByText(/Showing \d+ of 200 rows/)).toBeInTheDocument();
  });

  it('renders every row when below the virtualization threshold', () => {
    const models = makeModels(10);
    renderTable(models);
    expect(countDataRows()).toBe(10);
    // Small lists show a plain row count, not the windowed affordance.
    expect(screen.getByText(/^10 rows$/)).toBeInTheDocument();
  });

  it('re-sorts the rendered window when a column header is clicked', () => {
    renderTable(makeModels(200));

    // Default sort is rank_score desc → model_000 (highest score) is first.
    const before = screen.getAllByText(/^model_\d{3}$/)[0].textContent;
    expect(before).toBe('model_000');

    // Click "Test RMSE" header: ascending RMSE keeps model_000 first (lowest
    // RMSE), so click twice to flip to descending and surface the worst model.
    const rmseHeader = screen.getByTitle('Sort by Test RMSE');
    fireEvent.click(rmseHeader); // asc
    fireEvent.click(rmseHeader); // desc → highest RMSE (model_199) on top
    const afterDesc = screen.getAllByText(/^model_\d{3}$/)[0].textContent;
    expect(afterDesc).toBe('model_199');
  });
});
