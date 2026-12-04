/**
 * S1: numbers in the as-of result read as what their column headers say.
 *
 * Rendered from a recorded job on the GDIST FVM generator (see asofRecordedRun.ts).
 *
 * - "Random-entry percentile": the backend reports the share of random-entry
 *   totals the simulated total beats, from 0 to 1 (0.9715 for the holdout slice,
 *   1 for the tuning slice). Under a "percentile" header the cells must read as
 *   percentiles, about 97 and 100, not "1.0".
 * - "Holm p": the planted variant's adjusted p-values run from 0.036 down to
 *   6.6e-15. A p-value that small must not be printed as "0.000".
 */
import { afterEach, describe, expect, it, vi } from 'vitest';
import '@testing-library/jest-dom';
import { cleanup, render, screen, within } from '@testing-library/react';

vi.mock('react-plotly.js', () => ({
  default: (props: { data: unknown[] }) => <div data-testid="plotly" data-traces={props.data.length} />,
}));

vi.mock('../../../../api/signals', async () => {
  const actual = await vi.importActual<typeof import('../../../../api/signals')>('../../../../api/signals');
  const { RECORDED_ASOF_FIGURES } = await import('./asofRecordedRun');
  return {
    ...actual,
    // Charts are not under test here; every figure request gets one recorded figure.
    getSignalsFigure: () => Promise.resolve(RECORDED_ASOF_FIGURES.planted_equity_curve),
  };
});

import { AsofVariantView } from '../../../../features/dashboard/AsofWorkflowPanel';
import { RECORDED_ASOF_RESULT } from './asofRecordedRun';

const planted = RECORDED_ASOF_RESULT.variants.planted;

afterEach(() => {
  cleanup();
});

function renderPlanted(): void {
  render(<AsofVariantView variant="planted" data={planted} jobId="recorded-job" />);
}

/** Cells of the body row whose first cell reads `label`, in the table that has the given header. */
function rowCells(container: HTMLElement, label: string): HTMLElement[] {
  const row = within(container)
    .getAllByRole('row')
    .find((r) => within(r).queryAllByRole('cell')[0]?.textContent?.trim() === label);
  if (!row) throw new Error(`no row labelled ${label}`);
  return within(row).getAllByRole('cell');
}

function columnIndex(container: HTMLElement, header: string): number {
  const headers = within(container).getAllByRole('columnheader').map((h) => h.textContent?.trim());
  const index = headers.indexOf(header);
  if (index < 0) throw new Error(`no column ${header} in ${headers.join(' | ')}`);
  return index;
}

describe('as-of trade simulation table', () => {
  it('prints the random-entry percentile as a percentile, not as a 0-1 share', () => {
    expect(planted.trade.holdout?.baseline?.percentile).toBeCloseTo(0.9715, 4);
    expect(planted.trade.tuning?.baseline?.percentile).toBe(1);
    renderPlanted();
    const trade = screen.getByTestId('asof-trade-planted');
    const column = columnIndex(trade, 'Random-entry percentile');
    const holdout = rowCells(trade, 'holdout')[column].textContent?.trim() ?? '';
    const tuning = rowCells(trade, 'tuning')[column].textContent?.trim() ?? '';
    expect(holdout).toMatch(/^97(\.\d+)?/);
    expect(tuning).toMatch(/^100(\.0+)?/);
  });
});

describe('as-of signal table', () => {
  it('does not print a tiny Holm p-value as 0.000', () => {
    renderPlanted();
    const table = screen.getByTestId('asof-signal-table-planted');
    const column = columnIndex(table, 'Holm p');
    const tiny = planted.signal_by_horizon.filter((r) => r.slice === 'tuning' && (r.p_holm ?? 1) < 0.0005);
    expect(tiny.map((r) => r.horizon)).toEqual([2, 3, 4, 5, 6]);
    for (const row of tiny) {
      const text = rowCells(table, `M+${row.horizon}`)[column].textContent?.trim() ?? '';
      expect(text, `M+${row.horizon} (p = ${row.p_holm})`).not.toBe('0.000');
      expect(text, `M+${row.horizon} (p = ${row.p_holm})`).toMatch(/^<\s*0?\.0*1$|e-\d+$/i);
    }
    // A p-value that three decimals can show stays as it is.
    expect(rowCells(table, 'M+1')[column].textContent?.trim()).toBe('0.036');
  });
});
