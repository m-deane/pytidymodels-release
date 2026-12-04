/**
 * VirtualTable accessibility (UI redesign Phase 4 #13 / doc 04 §2.6).
 *
 * The div-based table exposes ARIA grid roles, aria-sort on sortable headers,
 * and keyboard-resizable column separators.
 */
import { describe, it, expect } from 'vitest';
import { render, screen, fireEvent, within } from '@testing-library/react';
import '@testing-library/jest-dom';
import { VirtualTable, type VirtualTableColumn } from '../VirtualTable';

interface Row {
  id: string;
  model: string;
  rmse: number;
}

const rows: Row[] = [
  { id: 'a', model: 'ARIMA', rmse: 12.4 },
  { id: 'b', model: 'XGBoost', rmse: 9.1 },
  { id: 'c', model: 'Prophet', rmse: 15.7 },
];

const columns: VirtualTableColumn<Row>[] = [
  { key: 'model', header: 'Model', sortable: true, width: 160 },
  { key: 'rmse', header: 'RMSE', sortable: true, align: 'right', width: 120 },
];

function renderTable() {
  return render(
    <VirtualTable
      data={rows}
      columns={columns}
      keyField="id"
      showScrollIndicator={false}
    />
  );
}

describe('VirtualTable ARIA grid semantics', () => {
  it('exposes role=grid with row/column counts', () => {
    renderTable();
    const grid = screen.getByRole('grid');
    expect(grid).toHaveAttribute('aria-rowcount', '3');
    expect(grid).toHaveAttribute('aria-colcount', '2');
  });

  it('marks sortable headers with aria-sort and updates on click', () => {
    renderTable();
    const headers = screen.getAllByRole('columnheader');
    expect(headers[0]).toHaveAttribute('aria-sort', 'none');
    fireEvent.click(headers[0]);
    expect(screen.getAllByRole('columnheader')[0]).toHaveAttribute('aria-sort', 'ascending');
    fireEvent.click(screen.getAllByRole('columnheader')[0]);
    expect(screen.getAllByRole('columnheader')[0]).toHaveAttribute('aria-sort', 'descending');
  });

  it('sorts via keyboard (Enter on a focused header)', () => {
    renderTable();
    const header = screen.getAllByRole('columnheader')[1];
    header.focus();
    fireEvent.keyDown(header, { key: 'Enter' });
    expect(screen.getAllByRole('columnheader')[1]).toHaveAttribute('aria-sort', 'ascending');
  });

  it('renders gridcells inside rows', () => {
    renderTable();
    const allRows = screen.getAllByRole('row');
    // header row + data rows
    expect(allRows.length).toBeGreaterThan(1);
    const dataRow = allRows[1];
    expect(within(dataRow).getAllByRole('gridcell').length).toBe(2);
  });

  it('exposes keyboard-resizable column separators', () => {
    renderTable();
    const separators = screen.getAllByRole('separator');
    expect(separators.length).toBeGreaterThan(0);
    const sep = separators[0];
    expect(sep).toHaveAttribute('tabindex', '0');
    expect(sep).toHaveAttribute('aria-orientation', 'vertical');
    // Arrow key resize does not throw and keeps the separator present.
    fireEvent.keyDown(sep, { key: 'ArrowRight' });
    fireEvent.keyDown(sep, { key: 'ArrowLeft' });
    expect(screen.getAllByRole('separator').length).toBe(separators.length);
  });
});
