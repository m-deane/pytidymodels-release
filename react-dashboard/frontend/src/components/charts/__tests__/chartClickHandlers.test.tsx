/**
 * Click-handler tests for DrillDownChart and TreemapChart.
 *
 * plotly.js 4 types onClick as (event: Plotly.PlotMouseEvent) => void, where a
 * point's x is Datum (string | number | Date | null) and treemap/bar `label`
 * is not on the base PlotDatum. These tests drive the real handlers through a
 * SafePlot stub so the label/x fallbacks are exercised, not just type-checked.
 */
import { describe, it, expect, vi, beforeEach } from 'vitest';
import { render, screen, act } from '@testing-library/react';

type ClickHandler = ((event: unknown) => void) | undefined;
const captured: { onClick: ClickHandler } = { onClick: undefined };

vi.mock('../SafePlot', () => ({
  SafePlot: (props: { onClick?: ClickHandler }) => {
    captured.onClick = props.onClick;
    return <div data-testid="plot" />;
  },
}));

import { DrillDownChart } from '../DrillDownChart';
import { TreemapChart } from '../TreemapChart';

const rows = [
  { region: 'North', site: 'A', value: 1 },
  { region: 'North', site: 'B', value: 2 },
  { region: 'South', site: 'C', value: 3 },
];

function click(points: unknown[]) {
  act(() => {
    captured.onClick?.({ points, event: new MouseEvent('click') });
  });
}

describe('DrillDownChart onClick', () => {
  beforeEach(() => {
    captured.onClick = undefined;
  });

  it('drills down using the point label', () => {
    render(<DrillDownChart data={rows} groupColumns={['region', 'site']} valueColumn="value" />);
    click([{ label: 'North', x: 'ignored' }]);
    expect(screen.getByTitle('Go up one level')).toBeTruthy();
    expect(screen.getAllByText('North').length).toBeGreaterThan(0);
  });

  it('falls back to x when the point has no label', () => {
    render(<DrillDownChart data={rows} groupColumns={['region', 'site']} valueColumn="value" />);
    click([{ x: 'South' }]);
    expect(screen.getAllByText('South').length).toBeGreaterThan(0);
    expect(screen.getByTitle('Go up one level')).toBeTruthy();
  });

  it('ignores an event with no points', () => {
    render(<DrillDownChart data={rows} groupColumns={['region', 'site']} valueColumn="value" />);
    click([]);
    expect(screen.queryByTitle('Go up one level')).toBeNull();
  });
});

describe('TreemapChart onClick', () => {
  beforeEach(() => {
    captured.onClick = undefined;
  });

  it('adds the clicked label to the zoom breadcrumb', () => {
    render(<TreemapChart data={rows} groupColumns={['region', 'site']} valueColumn="value" />);
    expect(screen.queryByText('North')).toBeNull();
    click([{ id: 'All/North', label: 'North' }]);
    expect(screen.getAllByText('North').length).toBeGreaterThan(0);
  });

  it('ignores a point without a label', () => {
    render(<TreemapChart data={rows} groupColumns={['region', 'site']} valueColumn="value" />);
    click([{ id: 'All/North' }]);
    expect(screen.queryByText('North')).toBeNull();
  });
});
