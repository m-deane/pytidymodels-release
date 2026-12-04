/**
 * R1 (Reports tab, filtering): a filter can be added to any report.
 *
 * The tab has Filter and Slicer tiles, but "Add Tile" lists only Metric Card,
 * Chart, Table, Text Note and Model Summary. The Interactive Report template
 * is the only way to get a filter, and a tile's type cannot be changed in the
 * editor, so no other report can be filtered by model, split or date.
 */
import { beforeEach, describe, expect, it } from 'vitest';
import { fireEvent, render, screen } from '@testing-library/react';
import '@testing-library/jest-dom';

import { TileGrid } from '../../../../components/reports/TileGrid';
import { useReportTileStore } from '../../../../store/reportTileStore';
import { useReportFilterStore } from '../../../../store/reportFilterStore';

describe('R1 add a filter to any report', () => {
  beforeEach(() => {
    useReportTileStore.getState().applyTemplate('blank');
    useReportFilterStore.getState().clearAllFilters();
  });

  it('lists Filter and Slicer in the Add Tile menu', () => {
    render(<TileGrid />);
    fireEvent.click(screen.getByRole('button', { name: /^Add Tile$/ }));
    // The menu is open: the tile types it has today are there.
    expect(screen.getByRole('button', { name: 'Metric Card' })).toBeInTheDocument();
    expect(screen.queryByRole('button', { name: /filter/i })).toBeInTheDocument();
    expect(screen.queryByRole('button', { name: /slicer|range/i })).toBeInTheDocument();
  });

  it('adds a filter tile to the report when Filter is chosen', () => {
    render(<TileGrid />);
    fireEvent.click(screen.getByRole('button', { name: /^Add Tile$/ }));
    const option = screen.queryByRole('button', { name: /filter/i });
    expect(option, 'a Filter entry in the Add Tile menu').not.toBeNull();
    fireEvent.click(option!);
    expect(useReportTileStore.getState().tiles.map((t) => t.type)).toEqual(['filter']);
  });
});
