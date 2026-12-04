/**
 * signalsFigureTheme — the figures below are the layouts and traces the
 * signals service returns for a three-table run (py_signals plotly backend),
 * with the data arrays shortened.
 */
import { describe, it, expect } from 'vitest';
import { themeServerFigure, themeServerLayout, themeServerTraces } from '../signalsFigureTheme';

const TIMESERIES = {
  data: ['#1a1a2e', '#16213e', '#b8c5d6'].map((color, i) => ({
    type: 'scatter',
    mode: 'lines',
    name: `M+${i}`,
    line: { color, width: 2 },
    x: ['2021-07-01T00:00:00', '2021-08-01T00:00:00'],
    y: [1, 2],
  })),
  layout: {
    template: { layout: { paper_bgcolor: 'white' } },
    shapes: [{ type: 'line', line: { color: 'black', width: 0.5 }, opacity: 0.5, x0: 0, x1: 1, xref: 'x domain', y0: 0, y1: 0, yref: 'y' }],
    legend: { yanchor: 'top', y: 0.99, xanchor: 'right', x: 0.99 },
    title: { text: 'Divergence Time Series' },
    xaxis: { title: { text: 'Date' } },
    yaxis: { title: { text: 'Divergence' } },
    width: 800,
    height: 480,
    hovermode: 'x unified',
  },
};

const WEEKS = Array.from({ length: 24 }, (_, i) => {
  const start = new Date(Date.UTC(2021, 5, 28 + 28 * i));
  const end = new Date(start.getTime() + 6 * 86_400_000);
  return `${start.toISOString().slice(0, 10)}/${end.toISOString().slice(0, 10)}`;
});

const HEATMAP = {
  data: [{ type: 'heatmap', colorscale: [[0, 'rgb(5,48,97)'], [1, 'rgb(103,0,31)']], x: WEEKS, y: ['M+1', 'M+0'], z: [[1], [2]] }],
  layout: {
    title: { text: 'Divergence Heatmap (divergence by relative_horizon)' },
    xaxis: { title: { text: 'Date' } },
    yaxis: { title: { text: 'Horizon' } },
    width: 1120,
    height: 640,
  },
};

describe('themeServerLayout', () => {
  it('docks the legend along the bottom instead of inside the plot', () => {
    const layout = themeServerLayout(TIMESERIES.layout);
    expect(layout.legend).toEqual({ orientation: 'h', yref: 'container', y: 0, yanchor: 'bottom', x: 0, xanchor: 'left' });
  });

  it('drops the fixed width and lets the x axis reserve room for its labels', () => {
    const layout = themeServerLayout(HEATMAP.layout);
    expect(layout).not.toHaveProperty('width');
    expect(layout.xaxis).toMatchObject({ automargin: true, title: { text: 'Date' } });
    expect(layout.margin).toEqual({ l: 50, r: 20, t: 50, b: 40 });
  });

  it('keeps a margin the server set', () => {
    const layout = themeServerLayout({ margin: { l: 10, r: 10, t: 10, b: 10 } });
    expect(layout.margin).toEqual({ l: 10, r: 10, t: 10, b: 10 });
  });

  it('recolours reference lines with the given colour', () => {
    const layout = themeServerLayout(TIMESERIES.layout, '#e6edf7');
    expect((layout.shapes as Array<{ line: unknown }>)[0].line).toEqual({ color: '#e6edf7', width: 0.5 });
  });
});

describe('themeServerTraces', () => {
  it('drops fixed series colours so the palette applies', () => {
    const traces = themeServerTraces(TIMESERIES.data) as Array<{ line: Record<string, unknown>; name: string }>;
    expect(traces.map((t) => t.line)).toEqual([{ width: 2 }, { width: 2 }, { width: 2 }]);
    expect(traces.map((t) => t.name)).toEqual(['M+0', 'M+1', 'M+2']);
    const [bar] = themeServerTraces([{ type: 'histogram', marker: { color: '#0f3460' }, opacity: 0.7 }]) as Array<{ marker: unknown }>;
    expect(bar.marker).toEqual({});
  });

  it('keeps colour scales and per-point colours', () => {
    expect(themeServerTraces(HEATMAP.data)).toEqual(HEATMAP.data);
    const points = [{ type: 'scatter', marker: { color: [1, 2, 3], colorscale: 'Viridis' } }];
    expect(themeServerTraces(points)).toEqual(points);
  });
});

describe('themeServerFigure', () => {
  it('labels a date-range axis with at most eight first days and keeps the data', () => {
    const { data, layout } = themeServerFigure(HEATMAP);
    const axis = layout.xaxis as { tickvals: string[]; ticktext: string[]; automargin: boolean };
    expect(axis.tickvals).toHaveLength(8);
    expect(axis.tickvals[0]).toBe(WEEKS[0]);
    expect(axis.tickvals[1]).toBe(WEEKS[3]);
    expect(axis.ticktext[0]).toBe('2021-06-28');
    expect(axis.ticktext.every((t) => /^\d{4}-\d{2}-\d{2}$/.test(t))).toBe(true);
    expect(axis.automargin).toBe(true);
    expect((data[0] as { x: string[] }).x).toEqual(WEEKS);
  });

  it('leaves a date or plain category axis to Plotly', () => {
    expect(themeServerFigure(TIMESERIES).layout.xaxis).not.toHaveProperty('tickvals');
    const months = { data: [{ type: 'heatmap', x: ['2021-07', '2021-08'], y: ['M+0'], z: [[1, 2]] }], layout: {} };
    expect(themeServerFigure(months).layout.xaxis).toEqual({ automargin: true });
  });

  it('hands the title back for the caption and leaves it off the plot', () => {
    const { layout, title } = themeServerFigure(HEATMAP);
    expect(title).toBe('Divergence Heatmap (divergence by relative_horizon)');
    expect(layout).not.toHaveProperty('title');
    expect(layout.margin).toEqual({ l: 50, r: 20, t: 36, b: 40 });
    expect(themeServerFigure({ data: [{}], layout: {} }).title).toBeNull();
  });
});
