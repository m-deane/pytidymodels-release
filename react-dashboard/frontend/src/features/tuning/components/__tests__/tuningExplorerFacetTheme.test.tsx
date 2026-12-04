/**
 * TuningExplorer chart chrome and the "Facet by" control.
 *
 * Chrome: the Tuning charts must leave paper, plot area and font colours to
 * SafePlot (which fills them from the active palette). Plotly cannot parse CSS
 * var() strings, so any var() reaching a layout falls back to white paper.
 *
 * Facets: panels are keyed by level and by the kind of number, so tuning
 * resample means and final-fit test scores never share a panel.
 *
 * The fixture uses the values of stored nested result d2fb448b (refinery
 * margins, Germany + Norway, rand_forest and boost_tree tuning `trees`). Only
 * the fetch boundary and the Plotly runtime are replaced; SafePlot is replaced
 * by a recorder that keeps each chart's layout and traces.
 */

import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest';
import { render, screen, fireEvent, within } from '@testing-library/react';
import '@testing-library/jest-dom';

const fetchApiMock = vi.fn();
vi.mock('../../../../api/client', () => ({
  fetchApi: (...args: unknown[]) => fetchApiMock(...args),
}));

interface RecordedPlot {
  data: Array<Record<string, unknown>>;
  layout: Record<string, unknown>;
}

const recorded: RecordedPlot[] = [];
vi.mock('../../../../components/charts/SafePlot', () => ({
  SafePlot: (props: RecordedPlot) => {
    recorded.push({ data: props.data, layout: props.layout });
    return (
      <div
        data-testid="safeplot"
        data-layout={JSON.stringify(props.layout)}
        data-traces={JSON.stringify(props.data)}
      />
    );
  },
}));

const activeResult = { jobId: 'job-nested-tune', id: 'job-nested-tune' };
vi.mock('../../../../store/resultsStore', () => ({
  useResultsStore: (selector: (s: { getActiveResult: () => typeof activeResult }) => unknown) =>
    selector({ getActiveResult: () => activeResult }),
}));

import { TuningExplorer } from '../TuningExplorer';

const RF = 'formula_1_rand_forest';
const BT = 'formula_1_boost_tree';

function tuning(wflow: string, model: string, trees: number, mean: number, std: number) {
  return { params: { trees }, metric: 'rmse', mean, std, n: 3, wflow_id: wflow, model, source: 'tuning', split: null };
}

function finalFit(group: string, mean: number) {
  return {
    params: { trees: 500, mtry: 2, min_n: 5 },
    metric: 'rmse',
    mean,
    std: null,
    n: null,
    wflow_id: RF,
    model: 'rand_forest',
    group,
    engine: 'sklearn',
    source: 'final_fit',
    split: 'test',
  };
}

const NESTED_LANDSCAPE = {
  available: true,
  combinations: [
    tuning(RF, 'rand_forest', 50, 1120.74, 27.05),
    tuning(RF, 'rand_forest', 125, 1121.41, 26.42),
    tuning(RF, 'rand_forest', 200, 1117.73, 26.37),
    tuning(BT, 'boost_tree', 50, 1472.14, 23.49),
    tuning(BT, 'boost_tree', 125, 1500.11, 25.79),
    tuning(BT, 'boost_tree', 200, 1500.8, 25.96),
    finalFit('Germany', 261.79),
    finalFit('Norway', 45.26),
  ],
  available_metrics: ['rmse'],
  best_params: { trees: 200 },
  one_se_params: { trees: 50 },
};

function plotIn(figure: HTMLElement): RecordedPlot {
  const node = within(figure).getByTestId('safeplot');
  return {
    layout: JSON.parse(node.getAttribute('data-layout') ?? '{}'),
    data: JSON.parse(node.getAttribute('data-traces') ?? '[]'),
  };
}

function allYValues(plot: RecordedPlot): number[] {
  return plot.data.flatMap((trace) => (trace.y as number[] | undefined) ?? []);
}

function figureByCaption(caption: RegExp): HTMLElement {
  const figures = screen.getAllByRole('figure');
  const match = figures.find((f) => caption.test(f.querySelector('figcaption')?.textContent ?? ''));
  expect(match, `no panel captioned ${caption}`).toBeDefined();
  return match as HTMLElement;
}

async function renderNested() {
  fetchApiMock.mockResolvedValue(NESTED_LANDSCAPE);
  render(<TuningExplorer />);
  await screen.findByText('Hyperparameter Tuning Results');
  fireEvent.change(screen.getByRole('combobox', { name: 'Parameter to plot' }), { target: { value: 'trees' } });
}

function chooseFacet(label: string) {
  const control = screen.getByRole('combobox', { name: 'Facet by' });
  const option = within(control).getByRole('option', { name: label }) as HTMLOptionElement;
  fireEvent.change(control, { target: { value: option.value } });
}

describe('TuningExplorer chart chrome', () => {
  beforeEach(() => {
    fetchApiMock.mockReset();
    recorded.length = 0;
  });

  it('leaves paper, plot area and font colours to SafePlot on every chart', async () => {
    await renderNested();
    expect(screen.getByText('Parameter Importance')).toBeInTheDocument();
    expect(recorded.length).toBeGreaterThanOrEqual(2);

    fireEvent.click(screen.getByRole('button', { name: /Parallel/ }));
    const parcoords = recorded.filter((p) => p.data.some((t) => t.type === 'parcoords'));
    expect(parcoords.length).toBeGreaterThan(0);

    for (const plot of recorded) {
      const layout = JSON.stringify(plot.layout);
      expect(layout).not.toContain('var(');
      expect(plot.layout).not.toHaveProperty('paper_bgcolor');
      expect(plot.layout).not.toHaveProperty('plot_bgcolor');
      expect(JSON.stringify(plot.layout.font ?? {})).not.toContain('color');
    }

    const trace = parcoords[parcoords.length - 1].data[0];
    for (const key of ['labelfont', 'tickfont', 'rangefont']) {
      expect(trace[key]).toBeDefined();
      expect(trace[key]).not.toHaveProperty('color');
    }
    const line = trace.line as { colorbar: Record<string, unknown> };
    expect(JSON.stringify(line.colorbar)).not.toContain('color"');
  });
});

/** The same run with each workflow's own Best / 1-SE selection, as the backend now sends it. */
const NESTED_WITH_SELECTIONS = {
  ...NESTED_LANDSCAPE,
  selections: [
    { wflow_id: RF, best_params: { trees: 200 }, one_se_params: { trees: 50 } },
    { wflow_id: BT, best_params: { trees: 50 }, one_se_params: { trees: 50 } },
  ],
};

// Palette tokens as the light palette in themes.css defines them.
const PALETTE = {
  '--success': '#14793a',
  '--info': '#1d4ed8',
  '--on-surface-muted': '#44546a',
  '--surface': '#ffffff',
};

interface MarkerTrace {
  name?: string;
  type?: string;
  marker?: { color?: unknown; line?: { color?: unknown } };
}

function markerColours(traces: MarkerTrace[], name: RegExp): unknown[] {
  return traces.filter((t) => name.test(t.name ?? '')).map((t) => t.marker?.color);
}

describe('TuningExplorer scatter marker colours', () => {
  beforeEach(() => {
    fetchApiMock.mockReset();
    recorded.length = 0;
    for (const [token, value] of Object.entries(PALETTE)) {
      document.documentElement.style.setProperty(token, value);
    }
  });

  afterEach(() => {
    for (const token of Object.keys(PALETTE)) document.documentElement.style.removeProperty(token);
  });

  it('gives Plotly the palette colours, the same in every panel and on the unfaceted chart', async () => {
    fetchApiMock.mockResolvedValue(NESTED_WITH_SELECTIONS);
    render(<TuningExplorer />);
    await screen.findByText('Hyperparameter Tuning Results');
    fireEvent.change(screen.getByRole('combobox', { name: 'Parameter to plot' }), { target: { value: 'trees' } });
    chooseFacet('Workflow');

    const panels = screen.getAllByRole('figure').map((f) => plotIn(f).data as MarkerTrace[]);
    // The boost_tree panel has no 1-SE trace, so Best is trace 1 there and
    // trace 2 in the rand_forest panel; its colour must not depend on that.
    const bestIndex = panels.map((traces) => traces.findIndex((t) => /^Best/.test(t.name ?? '')));
    expect(bestIndex.filter((i) => i >= 0).sort()).toEqual([1, 2]);

    const best = panels.flatMap((traces) => markerColours(traces, /^Best/));
    const normal = panels.flatMap((traces) => markerColours(traces, /^Configurations/));
    const oneSe = panels.flatMap((traces) => markerColours(traces, /^1-SE/));
    expect(best.length).toBe(2);
    expect(new Set(best)).toEqual(new Set([PALETTE['--success']]));
    expect(new Set(normal)).toEqual(new Set([PALETTE['--on-surface-muted']]));
    expect(new Set(oneSe)).toEqual(new Set([PALETTE['--info']]));

    recorded.length = 0;
    chooseFacet('None');
    const scatter = recorded.filter((p) => (p.layout.title as { text?: string } | undefined)?.text === 'trees vs RMSE');
    const traces = scatter[scatter.length - 1].data as MarkerTrace[];
    expect(markerColours(traces, /^Best/)).toEqual([PALETTE['--success']]);
    expect(markerColours(traces, /^1-SE/)).toEqual([PALETTE['--info']]);

    for (const plot of [...panels.flat(), ...traces]) {
      expect(JSON.stringify(plot)).not.toContain('var(');
    }
    for (const t of traces) expect(t.marker?.line?.color).toBe(PALETTE['--surface']);
  });
});

describe('TuningExplorer unfaceted scatter in a narrow container', () => {
  beforeEach(() => {
    fetchApiMock.mockReset();
    recorded.length = 0;
  });

  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('moves the title above the chart and the legend under the x-axis', async () => {
    vi.spyOn(HTMLElement.prototype, 'getBoundingClientRect').mockReturnValue({
      width: 292,
      height: 400,
      top: 0,
      left: 0,
      right: 292,
      bottom: 400,
      x: 0,
      y: 0,
      toJSON: () => ({}),
    } as DOMRect);
    fetchApiMock.mockResolvedValue(NESTED_WITH_SELECTIONS);
    render(<TuningExplorer />);
    await screen.findByText('Hyperparameter Tuning Results');
    fireEvent.change(screen.getByRole('combobox', { name: 'Parameter to plot' }), { target: { value: 'trees' } });

    const scatter = recorded.filter(
      (p) => (p.layout.xaxis as { title?: { text?: string } } | undefined)?.title?.text === 'trees' &&
        p.data.some((t) => t.type === 'scatter'),
    );
    const layout = scatter[scatter.length - 1].layout;
    expect(layout).not.toHaveProperty('title');
    expect(screen.getByText('trees vs RMSE')).toBeInTheDocument();

    const legend = layout.legend as { orientation: string; y: number; yanchor: string };
    expect(legend.orientation).toBe('h');
    expect(legend.yanchor).toBe('top');
    // Below the plot area, past the x-axis title: about 58px of the plot height left by the margins.
    const margin = layout.margin as { t: number; b: number };
    const plotHeight = (layout.height as number) - margin.t - margin.b;
    expect(legend.y * plotHeight).toBeCloseTo(-58, 6);
    expect(margin.b).toBeGreaterThanOrEqual(100);
  });

  it('keeps the in-chart title and the side legend at desktop width', async () => {
    fetchApiMock.mockResolvedValue(NESTED_WITH_SELECTIONS);
    render(<TuningExplorer />);
    await screen.findByText('Hyperparameter Tuning Results');
    fireEvent.change(screen.getByRole('combobox', { name: 'Parameter to plot' }), { target: { value: 'trees' } });
    const scatter = recorded.filter((p) => (p.layout.title as { text?: string } | undefined)?.text === 'trees vs RMSE');
    expect(scatter.length).toBeGreaterThan(0);
    expect(scatter[scatter.length - 1].layout.legend).not.toHaveProperty('orientation');
    expect(screen.queryByText('trees vs RMSE')).not.toBeInTheDocument();
  });
});

interface YAxisLayout {
  automargin?: boolean;
  title?: { text?: string; standoff?: number };
}

function yAxisOf(plot: RecordedPlot): YAxisLayout {
  return (plot.layout.yaxis ?? {}) as YAxisLayout;
}

/** The y axis must size its own left margin and hold its title off the tick labels. */
function expectRoomForTickLabels(plot: RecordedPlot, where: string) {
  const yaxis = yAxisOf(plot);
  expect(yaxis.automargin, `${where}: y axis keeps a fixed left margin`).toBe(true);
  expect(yaxis.title?.standoff, `${where}: y-axis title has no standoff`).toBeGreaterThan(0);
}

describe('TuningExplorer scatter y axis', () => {
  beforeEach(() => {
    fetchApiMock.mockReset();
    recorded.length = 0;
  });

  afterEach(() => {
    vi.restoreAllMocks();
  });

  function unfacetedScatter(): RecordedPlot {
    const scatter = recorded.filter(
      (p) => (p.layout.xaxis as { title?: { text?: string } } | undefined)?.title?.text === 'trees' &&
        p.data.some((t) => t.type === 'scatter'),
    );
    expect(scatter.length).toBeGreaterThan(0);
    return scatter[scatter.length - 1];
  }

  it('reserves room for the tick labels on the desktop chart and in every facet panel', async () => {
    await renderNested();
    const desktop = unfacetedScatter();
    expect(desktop.layout.title).toMatchObject({ text: 'trees vs RMSE' });
    expectRoomForTickLabels(desktop, 'desktop chart');
    expect(yAxisOf(desktop).title?.text).toBe('RMSE');

    chooseFacet('Workflow');
    const figures = screen.getAllByRole('figure');
    expect(figures).toHaveLength(3);
    for (const figure of figures) {
      const caption = figure.querySelector('figcaption')?.textContent ?? '';
      expectRoomForTickLabels(plotIn(figure), caption);
    }
    // The longer panel title keeps its text.
    const finalFit = plotIn(figureByCaption(new RegExp(`${RF} · final fit`)));
    expect(yAxisOf(finalFit).title?.text).toBe('RMSE · final fit, test split');
  });

  it('reserves room for the tick labels in a narrow container', async () => {
    vi.spyOn(HTMLElement.prototype, 'getBoundingClientRect').mockReturnValue({
      width: 292,
      height: 400,
      top: 0,
      left: 0,
      right: 292,
      bottom: 400,
      x: 0,
      y: 0,
      toJSON: () => ({}),
    } as DOMRect);
    await renderNested();
    const narrow = unfacetedScatter();
    expect(narrow.layout).not.toHaveProperty('title');
    expectRoomForTickLabels(narrow, 'narrow chart');
    // The fixed margin is only a floor for the axis to widen.
    expect((narrow.layout.margin as { l: number }).l).toBeLessThanOrEqual(60);
  });
});

/**
 * Rows without parameters draw the model comparison bar chart. Values are the
 * final-fit test rmse of an untuned nested refinery run (Germany + Norway,
 * linear_reg and rand_forest); the resample rows reuse the stored tuning means
 * and standard deviations above.
 */
function untuned(model: string, group: string, mean: number) {
  return {
    params: {},
    metric: 'rmse',
    mean,
    std: null,
    n: null,
    wflow_id: `formula_1_${model}`,
    model,
    group,
    engine: 'sklearn',
    source: 'final_fit',
    split: 'test',
  };
}

const UNTUNED_LANDSCAPE = {
  available: true,
  combinations: [
    untuned('linear_reg', 'Germany', 188.9),
    untuned('rand_forest', 'Germany', 261.79),
    untuned('linear_reg', 'Norway', 44.65),
    untuned('rand_forest', 'Norway', 45.26),
  ],
  available_metrics: [],
  best_params: null,
  one_se_params: null,
};

const RESAMPLED_WITHOUT_PARAMS = {
  available: true,
  combinations: [
    { ...tuning(RF, 'rand_forest', 200, 1117.73, 26.37), params: {} },
    { ...tuning(BT, 'boost_tree', 50, 1472.14, 23.49), params: {} },
  ],
  available_metrics: ['rmse'],
  best_params: null,
  one_se_params: null,
};

interface BarTrace {
  type?: string;
  text?: string[];
  textposition?: string;
  hovertemplate?: string;
  error_y?: { color?: string; array?: number[]; visible?: boolean };
  error_x?: { color?: string; array?: number[]; visible?: boolean };
}

describe('TuningExplorer model comparison bar chart', () => {
  const ON_SURFACE = '#d7e2ec';

  beforeEach(() => {
    fetchApiMock.mockReset();
    recorded.length = 0;
    document.documentElement.style.setProperty('--on-surface', ON_SURFACE);
  });

  afterEach(() => {
    document.documentElement.style.removeProperty('--on-surface');
  });

  async function renderBars(landscape: unknown): Promise<BarTrace> {
    fetchApiMock.mockResolvedValue(landscape);
    render(<TuningExplorer />);
    await screen.findByText('Model Configurations & Performance');
    const charts = recorded.filter((p) =>
      String((p.layout.title as { text?: string } | undefined)?.text ?? '').startsWith('Model Performance Comparison'),
    );
    expect(charts.length).toBeGreaterThan(0);
    const traces = charts[charts.length - 1].data as BarTrace[];
    expect(traces).toHaveLength(1);
    expect(traces[0].type).toBe('bar');
    return traces[0];
  }

  it('keeps the hover text off the bars', async () => {
    const trace = await renderBars(UNTUNED_LANDSCAPE);
    // Sorted best first; each bar's text is its hover label, several lines long.
    expect(trace.text).toHaveLength(4);
    expect(trace.text?.[0]).toBe(
      'RMSE: 44.65<br>Model: linear_reg<br>Engine: sklearn<br>Workflow: formula_1_linear_reg<br>Group: Norway',
    );
    expect(trace.hovertemplate).toBe('%{text}<extra></extra>');
    expect(trace.textposition).toBe('none');
    // No row has a standard deviation, so there are no error bars.
    expect(trace.error_y).toBeUndefined();
  });

  it('draws error bars in the palette text colour', async () => {
    const trace = await renderBars(RESAMPLED_WITHOUT_PARAMS);
    expect(trace.error_y).toMatchObject({ visible: true, array: [26.37, 23.49], color: ON_SURFACE });
    expect(trace.textposition).toBe('none');
  });
});

describe('TuningExplorer facet by workflow, model type and group', () => {
  beforeEach(() => {
    fetchApiMock.mockReset();
    recorded.length = 0;
  });

  it('offers the three dimensions present in a nested run', async () => {
    await renderNested();
    const control = screen.getByRole('combobox', { name: 'Facet by' });
    const labels = within(control).getAllByRole('option').map((o) => o.textContent);
    expect(labels).toEqual(['None', 'Workflow', 'Model type', 'Group']);
  });

  it('faceting by group keeps the pooled tuning panel apart from each final-fit panel', async () => {
    await renderNested();
    chooseFacet('Group');

    const captions = screen.getAllByRole('figure').map((f) => f.querySelector('figcaption')?.textContent);
    expect(captions).toEqual([
      'Group: Germany · final fit, test split · 1 configuration',
      'Group: Norway · final fit, test split · 1 configuration',
      'Group: all groups (pooled tuning) · tuning resamples · 6 configurations',
    ]);

    const germany = plotIn(figureByCaption(/^Group: Germany/));
    expect((germany.layout.yaxis as { title: { text: string } }).title.text).toBe('RMSE · final fit, test split');
    expect(allYValues(germany)).toEqual([261.79]);
    expect(germany.layout).not.toHaveProperty('title');

    const pooled = plotIn(figureByCaption(/pooled tuning/));
    expect(allYValues(pooled).sort((a, b) => a - b)).toEqual([1117.73, 1120.74, 1121.41, 1472.14, 1500.11, 1500.8]);
    expect(screen.getByText('Each panel uses its own axis scales.')).toBeInTheDocument();
  });

  it('faceting by workflow splits a workflow into its tuning and final-fit panels', async () => {
    await renderNested();
    chooseFacet('Workflow');

    const figures = screen.getAllByRole('figure');
    expect(figures.map((f) => f.querySelector('figcaption')?.textContent)).toEqual([
      `Workflow: ${BT} · tuning resamples · 3 configurations`,
      `Workflow: ${RF} · tuning resamples · 3 configurations`,
      `Workflow: ${RF} · final fit, test split · 2 configurations`,
    ]);

    const rfFinal = plotIn(figureByCaption(new RegExp(`${RF} · final fit`)));
    expect(allYValues(rfFinal)).toEqual([261.79, 45.26]);

    const rfTuning = plotIn(figureByCaption(new RegExp(`${RF} · tuning resamples`)));
    const rfTuningValues = allYValues(rfTuning);
    expect(rfTuningValues.sort((a, b) => a - b)).toEqual([1117.73, 1120.74, 1121.41]);
    expect(rfTuningValues).not.toContain(261.79);
  });

  it('faceting by model type labels panels with the model type', async () => {
    await renderNested();
    chooseFacet('Model type');
    const captions = screen.getAllByRole('figure').map((f) => f.querySelector('figcaption')?.textContent);
    expect(captions).toEqual([
      'Model type: boost_tree · tuning resamples · 3 configurations',
      'Model type: rand_forest · tuning resamples · 3 configurations',
      'Model type: rand_forest · final fit, test split · 2 configurations',
    ]);
  });

  it('None renders the single unfaceted chart', async () => {
    await renderNested();
    chooseFacet('Group');
    expect(screen.getAllByRole('figure')).toHaveLength(3);

    recorded.length = 0;
    chooseFacet('None');
    expect(screen.queryAllByRole('figure')).toHaveLength(0);
    const scatter = recorded.filter((p) => (p.layout.title as { text?: string } | undefined)?.text === 'trees vs RMSE');
    expect(scatter.length).toBeGreaterThan(0);
  });

  it('shows no facet control when a run has one workflow and no groups', async () => {
    fetchApiMock.mockResolvedValue({
      available: true,
      combinations: [
        tuning(RF, 'rand_forest', 50, 1120.74, 27.05),
        tuning(RF, 'rand_forest', 200, 1117.73, 26.37),
      ],
      available_metrics: ['rmse'],
      best_params: { trees: 200 },
      one_se_params: null,
    });
    render(<TuningExplorer />);
    await screen.findByText('Hyperparameter Tuning Results');
    expect(screen.getByRole('combobox', { name: 'Parameter to plot' })).toBeInTheDocument();
    expect(screen.queryByRole('combobox', { name: 'Facet by' })).not.toBeInTheDocument();
  });

  it('caps the grid at 12 panels and says how many are hidden', async () => {
    const groups = Array.from({ length: 14 }, (_, i) => `G${String(i + 1).padStart(2, '0')}`);
    fetchApiMock.mockResolvedValue({
      available: true,
      combinations: groups.map((g, i) => ({ ...finalFit(g, 40 + i), params: { trees: 500 } })),
      available_metrics: ['rmse'],
      best_params: null,
      one_se_params: null,
    });
    render(<TuningExplorer />);
    await screen.findByText('Hyperparameter Tuning Results');
    chooseFacet('Group');

    expect(screen.getAllByRole('figure')).toHaveLength(12);
    expect(screen.getByText(/Showing the first 12 of 14 panels\./)).toBeInTheDocument();
  });
});
