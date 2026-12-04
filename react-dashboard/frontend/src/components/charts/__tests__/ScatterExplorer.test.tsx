/**
 * ScatterExplorer: the controls it shows, which of them each plot type
 * enables, and the traces it hands to Plotly. Rows are the dashboard's
 * refinery_margins.csv sample.
 */
import { readFileSync } from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { beforeEach, describe, expect, it, vi } from 'vitest';
import '@testing-library/jest-dom';
import React from 'react';
import { fireEvent, render, screen, within } from '@testing-library/react';

// Every Plot the explorer renders, newest last.
const plots: Array<{ data: Array<Record<string, unknown>>; layout: Record<string, unknown> }> = [];
vi.mock('react-plotly.js', () => ({
  __esModule: true,
  default: (props: { data: Array<Record<string, unknown>>; layout: Record<string, unknown> }) => {
    plots.push(props);
    return React.createElement('div', { 'data-testid': 'plotly-chart' });
  },
}));

import { ScatterExplorer, type ExplorerPanelSource } from '../ScatterExplorer';
import { asOfPanelsQuery } from '../../../features/dashboard/asOfPanelsRequest';
import {
  PLOT_TYPE_OPTIONS,
  TRENDLINE_OPTIONS,
  columnSplit,
  datePartSplits,
} from '../scatterExplorerData';

const SAMPLE = path.resolve(
  path.dirname(fileURLToPath(import.meta.url)),
  '../../../../../backend/sample_data/refinery_margins.csv',
);
const lines = readFileSync(SAMPLE, 'utf8').trim().split(/\r?\n/);
const header = lines[0].split(',');
const refinery: Record<string, unknown>[] = lines.slice(1).map((line) => {
  const cells = line.split(',');
  const row: Record<string, unknown> = {};
  header.forEach((column, i) => {
    row[column] = column === 'date' || column === 'country' ? cells[i] : cells[i] === '' ? null : Number(cells[i]);
  });
  return row;
});

const COLUMNS = ['refinery_kbd', 'brent', 'dubai'].map((name) => ({ value: name, label: name }));
const SPLITS = [...datePartSplits('date'), columnSplit('country', 'Group (country)', '__group__')];

type Trace = Record<string, unknown> & { x: number[]; y: number[]; name?: string; mode?: string; type?: string };
const lastPlot = () => plots[plots.length - 1];
const traces = () => lastPlot().data as Trace[];
const markers = () => traces().filter((t) => String(t.mode).includes('markers'));
const select = (label: string) => screen.getByLabelText(label) as HTMLSelectElement;
const choose = (label: string, optionLabel: string) => {
  const control = select(label);
  const option = within(control).getByRole('option', { name: optionLabel }) as HTMLOptionElement;
  fireEvent.change(control, { target: { value: option.value } });
};
const optionLabels = (label: string) =>
  within(select(label)).getAllByRole('option').map((o) => o.textContent);

function renderExplorer(extra: Partial<React.ComponentProps<typeof ScatterExplorer>> = {}) {
  return render(
    <ScatterExplorer rows={refinery} columns={COLUMNS} defaultX="brent" defaultY="refinery_kbd" splits={SPLITS} {...extra} />,
  );
}

beforeEach(() => {
  plots.length = 0;
});

describe('ScatterExplorer controls', () => {
  it('renders six labelled selects with the shared option lists', () => {
    renderExplorer();
    for (const label of ['X Axis', 'Y Axis', 'Plot Type', 'Color By', 'Trendline', 'Facet By']) {
      expect(select(label).tagName).toBe('SELECT');
    }
    expect(optionLabels('Plot Type')).toEqual(PLOT_TYPE_OPTIONS.map((o) => o.label));
    expect(optionLabels('Trendline')).toEqual(TRENDLINE_OPTIONS.map((o) => o.label));
    expect(optionLabels('Color By')).toEqual(['None', 'Month', 'Quarter', 'Year', 'Group (country)']);
    expect(optionLabels('Facet By')).toEqual(['None', 'Month', 'Quarter', 'Year', 'Group (country)']);
    expect(select('X Axis').value).toBe('brent');
    expect(select('Y Axis').value).toBe('refinery_kbd');
  });

  it('disables the controls Hexbin cannot use and gives them back, values kept, on Scatter', () => {
    renderExplorer();
    choose('Color By', 'Year');
    choose('Trendline', 'OLS');
    choose('Facet By', 'Group (country)');

    choose('Plot Type', 'Hexbin');
    for (const label of ['Color By', 'Trendline', 'Facet By']) {
      expect(select(label)).toBeDisabled();
      expect(select(label).title).toMatch(/^Hexbin does not use/);
    }
    expect(select('X Axis')).toBeEnabled();
    // The choices are kept while disabled.
    expect(select('Color By').value).toBe('__year__');
    expect(select('Trendline').value).toBe('ols');
    expect(select('Facet By').value).toBe('__group__');

    choose('Plot Type', 'Scatter');
    for (const label of ['Color By', 'Trendline', 'Facet By']) expect(select(label)).toBeEnabled();
    expect(lastPlot().layout.grid).toBeTruthy();
    expect(new Set(markers().map((t) => t.name)).size).toBe(16);
  });

  it('keeps colour on Joint and Regression but not trend line or facets', () => {
    renderExplorer();
    for (const plotType of ['Joint', 'Regression']) {
      choose('Plot Type', plotType);
      expect(select('Color By')).toBeEnabled();
      expect(select('Trendline')).toBeDisabled();
      expect(select('Facet By')).toBeDisabled();
    }
    choose('Plot Type', 'Contour');
    expect(select('Color By')).toBeDisabled();
    choose('Plot Type', 'Quantile Scatter');
    expect(select('Color By')).toBeDisabled();
    expect(screen.getByText('Quantile groups:')).toBeInTheDocument();
  });
});

describe('ScatterExplorer plot', () => {
  it('draws every complete row once and no trend line by default', () => {
    renderExplorer();
    expect(traces()).toHaveLength(1);
    expect(markers()[0].x).toHaveLength(1920);
    expect(markers()[0].type).toBe('scatter');
  });

  it('orders month colours January to December', () => {
    renderExplorer();
    choose('Color By', 'Month');
    expect(markers().map((t) => t.name)).toEqual([
      'Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec',
    ]);
    expect(markers().reduce((sum, t) => sum + t.x.length, 0)).toBe(1920);
  });

  it('adds an OLS trace, and a LOWESS line through every point', () => {
    renderExplorer();
    choose('Trendline', 'OLS');
    const ols = traces().find((t) => t.mode === 'lines');
    expect(ols?.name).toMatch(/^OLS \(R²=\d\.\d{3}\)$/);
    expect(ols?.x).toHaveLength(2);

    choose('Trendline', 'LOWESS');
    const lowess = traces().find((t) => t.mode === 'lines');
    expect(lowess?.name).toBe('LOWESS');
    expect(lowess?.y).toHaveLength(1920);
  });

  it('facets by country into ten titled panels of 192 points', () => {
    renderExplorer();
    choose('Facet By', 'Group (country)');
    const annotations = lastPlot().layout.annotations as Array<{ text: string; xref: string }>;
    expect(annotations).toHaveLength(10);
    expect(annotations.map((a) => a.text)).toContain('Russian Federation');
    expect(annotations[0].xref).toBe('x domain');
    expect(annotations[9].xref).toBe('x10 domain');
    expect(markers()).toHaveLength(10);
    expect(new Set(markers().map((t) => t.xaxis)).size).toBe(10);
    for (const trace of markers()) expect(trace.x).toHaveLength(192);
    expect(lastPlot().layout.showlegend).toBe(false);

    // Colour inside the panels: 16 years in each, one legend entry per year.
    choose('Color By', 'Year');
    expect(markers()).toHaveLength(160);
    expect(markers().filter((t) => t.showlegend)).toHaveLength(16);
    expect(markers().filter((t) => t.showlegend).map((t) => t.legendrank)).toEqual(
      Array.from({ length: 16 }, (_, i) => 1000 + i),
    );
    expect(markers().every((t) => t.legendgroup === t.name)).toBe(true);
    expect(lastPlot().layout.showlegend).toBe(true);

    // One trend line per panel.
    choose('Trendline', 'OLS');
    expect(traces().filter((t) => t.mode === 'lines')).toHaveLength(10);
  });

  it('keeps a chart title clear of the panel titles', () => {
    const layout = { title: { text: 'Actual vs Fitted' }, margin: { t: 40, l: 70 } };
    renderExplorer({ layout });
    expect(lastPlot().layout.margin).toMatchObject({ t: 40, l: 70 });
    choose('Facet By', 'Group (country)');
    expect(lastPlot().layout.margin).toMatchObject({ t: 68, l: 70 });
    expect(lastPlot().layout.title).toEqual({ text: 'Actual vs Fitted', pad: { b: 28 } });
    const annotations = lastPlot().layout.annotations as Array<{ y: number; yanchor: string }>;
    expect(annotations.every((a) => a.y === 1 && a.yanchor === 'bottom')).toBe(true);
  });

  it('falls back to one plot when the facet variable has more than 20 values', () => {
    const manyValues = columnSplit('refinery_kbd', 'refinery_kbd');
    renderExplorer({ splits: [manyValues] });
    choose('Facet By', 'refinery_kbd');
    expect(lastPlot().layout.grid).toBeUndefined();
    expect(markers()).toHaveLength(1);
    expect(markers()[0].x).toHaveLength(1920);
  });

  it('says why a facet variable with 21 values is drawn as one plot, and stays quiet at 20', () => {
    const bucket = (size: number): ExplorerSplit => ({
      value: `bucket${size}`,
      label: `Bucket of ${size}`,
      categoryOf: (_row, index) => ({ label: `b${index % size}`, order: index % size }),
    });
    renderExplorer({ splits: [bucket(20), bucket(21)] });
    expect(screen.queryByTestId('scatter-explorer-facet-limit')).toBeNull();

    choose('Facet By', 'Bucket of 20');
    expect(lastPlot().layout.annotations).toHaveLength(20);
    expect(screen.queryByTestId('scatter-explorer-facet-limit')).toBeNull();

    choose('Facet By', 'Bucket of 21');
    expect(lastPlot().layout.grid).toBeUndefined();
    expect(markers()).toHaveLength(1);
    expect(markers()[0].x).toHaveLength(1920);
    expect(screen.getByTestId('scatter-explorer-facet-limit').textContent).toBe(
      'Bucket of 21 has 21 values. Facet By draws up to 20 panels, so one plot is shown.',
    );

    // A plot type that ignores Facet By has nothing to explain.
    choose('Plot Type', 'Hexbin');
    expect(screen.queryByTestId('scatter-explorer-facet-limit')).toBeNull();
  });

  it('draws markers with WebGL above 20,000 points', () => {
    const many = Array.from({ length: 20_001 }, (_, i) => ({ a: i, b: (i * 31) % 977 }));
    render(
      <ScatterExplorer
        rows={many}
        columns={[{ value: 'a', label: 'a' }, { value: 'b', label: 'b' }]}
        splits={[]}
      />,
    );
    expect(markers()[0].type).toBe('scattergl');
    expect(markers()[0].x).toHaveLength(20_001);
  });

  it('leaves a row with a missing x or y out, and says so when nothing is left', () => {
    const rows = [{ a: 1, b: 2 }, { a: null, b: 3 }, { a: 4 }, { a: 5, b: '' }, { a: 0, b: 0 }];
    const columns = [{ value: 'a', label: 'a' }, { value: 'b', label: 'b' }];
    const { unmount } = render(<ScatterExplorer rows={rows} columns={columns} splits={[]} />);
    expect(markers()[0].x).toEqual([1, 0]);
    unmount();
    render(<ScatterExplorer rows={[{ a: null, b: 1 }]} columns={columns} splits={[]} />);
    expect(screen.getByText('No valid data points')).toBeInTheDocument();
  });
});

describe('ScatterExplorer on a narrow container', () => {
  /** Reports a fixed width for every observed element, as a 390px phone would. */
  function stubWidth(width: number) {
    class FixedWidthObserver {
      private readonly callback: ResizeObserverCallback;
      constructor(callback: ResizeObserverCallback) {
        this.callback = callback;
      }
      observe(target: Element) {
        this.callback(
          [{ target, contentRect: { width } } as unknown as ResizeObserverEntry],
          this as unknown as ResizeObserver,
        );
      }
      unobserve() {}
      disconnect() {}
    }
    vi.stubGlobal('ResizeObserver', FixedWidthObserver);
  }

  it('stacks the facet panels and lists the legend under the plot', () => {
    stubWidth(358);
    // The first panel holds only the last four years, so legend order must
    // come from the categories and not from the order the traces are drawn in.
    const rows = refinery.map((row) => ({ ...row, era: String(row.date) >= '2018' ? 'a: late' : 'b: early' }));
    renderExplorer({ rows, splits: [...SPLITS, columnSplit('era')] });
    choose('Facet By', 'era');
    choose('Color By', 'Year');
    expect(markers()[0].name).toBe('2018');
    expect(lastPlot().layout.grid).toMatchObject({ rows: 2, columns: 1 });
    expect(lastPlot().layout.height).toBe(500);
    expect(lastPlot().layout.showlegend).toBe(false);
    const items = within(screen.getByTestId('scatter-explorer-legend')).getAllByRole('listitem');
    expect(items.map((item) => item.textContent)).toEqual(Array.from({ length: 16 }, (_, i) => String(2006 + i)));
    vi.unstubAllGlobals();
  });

  it('keeps three panels a row and the chart legend on a wide container', () => {
    stubWidth(1080);
    renderExplorer();
    choose('Facet By', 'Group (country)');
    choose('Color By', 'Year');
    expect(lastPlot().layout.grid).toMatchObject({ rows: 4, columns: 3 });
    expect(lastPlot().layout.showlegend).toBe(true);
    expect(screen.queryByTestId('scatter-explorer-legend')).toBeNull();
    vi.unstubAllGlobals();
  });
});

describe('ScatterExplorer identity line', () => {
  const identity = { x: 'brent', y: 'dubai', name: 'Perfect Fit' };

  it('is drawn on the configured pair only, and only on the plain scatter', () => {
    renderExplorer({ defaultY: 'dubai', identityLine: identity });
    const line = traces().find((t) => t.name === 'Perfect Fit');
    expect(line?.mode).toBe('lines');
    expect(line?.x).toEqual(line?.y);

    choose('Y Axis', 'refinery_kbd');
    expect(traces().some((t) => t.name === 'Perfect Fit')).toBe(false);

    choose('Y Axis', 'dubai');
    expect(traces().some((t) => t.name === 'Perfect Fit')).toBe(true);
  });

  it('uses the default colour split when it is offered', () => {
    renderExplorer({ defaultY: 'dubai', identityLine: identity, defaultColorBy: '__year__' });
    expect(select('Color By').value).toBe('__year__');
    expect(markers()).toHaveLength(16);
    expect(traces().some((t) => t.name === 'Perfect Fit')).toBe(true);
  });
});

describe('ScatterExplorer panel source', () => {
  const algeria = refinery.filter((r) => r.country === 'Algeria');
  const source = (panels: ExplorerPanelSource['panels'], error: string | null = null): ExplorerPanelSource => ({
    value: '__as_of__',
    label: 'As-of date (as_of_date)',
    panels,
    note: '2 of 80 as-of dates, evenly spaced.',
    error,
  });

  it('offers the source under Facet By and draws its panels with their titles', () => {
    const onFacetChange = vi.fn();
    const ready = source([
      { title: 'As of 2020-03-31', rows: algeria.slice(0, 40) },
      { title: 'As of 2021-06-30', rows: algeria.slice(0, 90) },
    ]);
    renderExplorer({ panelSource: ready, onFacetChange });
    expect(optionLabels('Facet By')).toContain('As-of date (as_of_date)');

    choose('Facet By', 'As-of date (as_of_date)');
    expect(onFacetChange).toHaveBeenCalledWith('__as_of__');
    const annotations = lastPlot().layout.annotations as Array<{ text: string }>;
    expect(annotations.map((a) => a.text)).toEqual(['As of 2020-03-31', 'As of 2021-06-30']);
    expect(markers().map((t) => t.x.length)).toEqual([40, 90]);
    expect(screen.getByTestId('scatter-explorer-note')).toHaveTextContent('2 of 80 as-of dates');
  });

  it('shows a loading line until the panels arrive, and the error if they fail', () => {
    const { rerender } = renderExplorer({ panelSource: source(null) });
    choose('Facet By', 'As-of date (as_of_date)');
    expect(screen.getByText('Loading As-of date (as_of_date)...')).toBeInTheDocument();

    rerender(
      <ScatterExplorer
        rows={refinery}
        columns={COLUMNS}
        defaultX="brent"
        defaultY="refinery_kbd"
        splits={SPLITS}
        panelSource={source(null, 'Date column not found: nope')}
      />,
    );
    expect(screen.getByText('Date column not found: nope')).toBeInTheDocument();
  });

  it('draws panels again only once they carry the columns of the current view', () => {
    const narrow = (columns: string[]) => (row: Record<string, unknown>) =>
      Object.fromEntries(columns.map((name) => [name, row[name]]));
    const carrying = (columns: string[]): ExplorerPanelSource => ({
      ...source([
        { title: 'As of 2020-03-31', rows: algeria.slice(0, 40).map(narrow(columns)) },
        { title: 'As of 2021-06-30', rows: algeria.slice(0, 90).map(narrow(columns)) },
      ]),
      columns,
    });
    const props = { rows: refinery, columns: COLUMNS, defaultX: 'brent', defaultY: 'refinery_kbd', splits: SPLITS };
    const { rerender } = render(<ScatterExplorer {...props} panelSource={carrying(['brent', 'refinery_kbd'])} />);
    choose('Facet By', 'As-of date (as_of_date)');
    expect(markers().map((t) => t.x.length)).toEqual([40, 90]);

    // X moves to a column the loaded panels do not hold: no plot, a loading line.
    const drawn = plots.length;
    choose('X Axis', 'dubai');
    expect(screen.getByText('Loading As-of date (as_of_date)...')).toBeInTheDocument();
    expect(screen.queryByTestId('plotly-chart')).not.toBeInTheDocument();
    expect(plots).toHaveLength(drawn);

    rerender(<ScatterExplorer {...props} panelSource={carrying(['dubai', 'refinery_kbd'])} />);
    expect(markers().map((t) => t.x.length)).toEqual([40, 90]);
    expect(markers()[0].x).toEqual(algeria.slice(0, 40).map((row) => row.dubai));

    // Colour by a column the panels lack: loading again, not one "unknown" group.
    choose('Color By', 'Group (country)');
    expect(screen.getByText('Loading As-of date (as_of_date)...')).toBeInTheDocument();
    rerender(<ScatterExplorer {...props} panelSource={carrying(['dubai', 'refinery_kbd', 'country'])} />);
    expect(screen.queryByText('Loading As-of date (as_of_date)...')).not.toBeInTheDocument();
    expect(markers().map((t) => t.x.length)).toEqual([40, 90]);
  });
});

describe('ScatterExplorer panel columns and the as-of panels request', () => {
  // The page's wiring: the explorer reports its columns, the page puts them in the request.
  function Page({ onQuery }: { onQuery: (query: string) => void }) {
    const [columns, setColumns] = React.useState<string[] | null | undefined>(undefined);
    React.useEffect(() => {
      if (columns === undefined) return;
      onQuery(
        asOfPanelsQuery({
          vintageColumn: 'as_of_date',
          dateColumn: 'date',
          selection: 'latest',
          filterColumn: 'country',
          filterGroups: ['Algeria', 'Norway'],
          columns,
        }),
      );
    }, [columns, onQuery]);
    return (
      <ScatterExplorer
        rows={refinery}
        columns={COLUMNS}
        defaultX="brent"
        defaultY="refinery_kbd"
        splits={SPLITS}
        onPanelColumnsChange={setColumns}
      />
    );
  }
  const requested = (query: string) => new URLSearchParams(query).getAll('columns');

  it('requests the X, Y and Color By columns, and a new set when one of them changes', () => {
    const queries: string[] = [];
    render(<Page onQuery={(query) => queries.push(query)} />);
    expect(queries).toHaveLength(1);
    expect(requested(queries[0])).toEqual(['brent', 'refinery_kbd']);
    const first = new URLSearchParams(queries[0]);
    expect(first.get('vintage_column')).toBe('as_of_date');
    expect(first.get('date_column')).toBe('date');
    expect(first.get('groups')).toBe('Algeria,Norway');

    choose('X Axis', 'dubai');
    expect(queries).toHaveLength(2);
    expect(requested(queries[1])).toEqual(['dubai', 'refinery_kbd']);

    choose('Y Axis', 'brent');
    expect(requested(queries[2])).toEqual(['dubai', 'brent']);

    // A colour split adds the column it reads: the group column, or the date for a date part.
    choose('Color By', 'Group (country)');
    expect(requested(queries[3])).toEqual(['dubai', 'brent', 'country']);
    choose('Color By', 'Year');
    expect(requested(queries[4])).toEqual(['dubai', 'brent', 'date']);
    choose('Color By', 'Quarter');
    expect(queries).toHaveLength(5);
    choose('Color By', 'None');
    expect(requested(queries[5])).toEqual(['dubai', 'brent']);

    // Trendline and Facet By read no further column.
    choose('Trendline', TRENDLINE_OPTIONS[1].label);
    choose('Facet By', 'Year');
    expect(queries).toHaveLength(6);

    // X and Y on one column ask for it once.
    choose('Y Axis', 'dubai');
    expect(requested(queries[6])).toEqual(['dubai']);
  });

  it('asks for every column when a colour split does not say which it reads', () => {
    const reported: Array<string[] | null> = [];
    const opaque = { value: 'opaque', label: 'Opaque', categoryOf: () => ({ label: 'a', order: 0 }) };
    render(
      <ScatterExplorer
        rows={refinery}
        columns={COLUMNS}
        defaultX="brent"
        defaultY="refinery_kbd"
        splits={[...SPLITS, opaque]}
        onPanelColumnsChange={(columns) => reported.push(columns)}
      />,
    );
    choose('Color By', 'Opaque');
    // null: the split may read any column. The endpoint requires named
    // columns, so the Explore page loads no as-of panels for this choice.
    expect(reported[reported.length - 1]).toBeNull();
  });
});
