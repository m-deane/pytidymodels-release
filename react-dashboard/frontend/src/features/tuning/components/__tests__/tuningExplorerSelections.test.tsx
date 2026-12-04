/**
 * TuningExplorer: which rows the Tuning charts mark and which they plot.
 *
 * - Best / 1-SE markers belong to the workflow whose tuner selected them. A
 *   panel for another workflow never stars a row just because it shares the
 *   selected parameter values.
 * - A row that does not carry the plotted parameter (another workflow's row) is
 *   missing, not zero: it is not drawn, and a facet level with no such values
 *   gets no panel.
 * - Parameter importance is a share of variance, so it never exceeds 100%.
 *
 * Fixture values come from real refinery_margins runs through the dashboard
 * backend (tune_grid, grid_levels 3, vfold v=3, seed 1):
 * - nested Germany + Norway, rand_forest and boost_tree tuning `trees`
 *   (job 6282780d; same values as stored result d2fb448b), and
 * - standard Norway, linear_reg tuning penalty/mixture and boost_tree tuning
 *   `trees` (job c9d202bb), in the shape results stored before this change
 *   carry: null for every parameter another workflow tunes, and no record of
 *   which workflow best_params came from.
 *
 * Only the fetch boundary and the Plotly runtime are replaced; SafePlot is
 * replaced by a recorder that keeps each chart's layout and traces.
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

const activeResult = { jobId: 'job-selections', id: 'job-selections' };
vi.mock('../../../../store/resultsStore', () => ({
  useResultsStore: (selector: (s: { getActiveResult: () => typeof activeResult }) => unknown) =>
    selector({ getActiveResult: () => activeResult }),
}));

import { TuningExplorer } from '../TuningExplorer';

const RF = 'formula_1_rand_forest';
const BT = 'formula_1_boost_tree';
const LR = 'formula_1_linear_reg';

// ---------------------------------------------------------------
// Nested run 6282780d (Germany + Norway, rand_forest + boost_tree)
// ---------------------------------------------------------------

function treeRow(wflow: string, model: string, trees: number, mean: number, std: number) {
  return { params: { trees }, metric: 'rmse', mean, std, n: 3, wflow_id: wflow, model, source: 'tuning', split: null };
}

function rfFinalFit(group: string, mean: number) {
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

const NESTED_ROWS = [
  treeRow(RF, 'rand_forest', 50, 1120.7406205279929, 27.04848237000735),
  treeRow(RF, 'rand_forest', 125, 1121.411492822139, 26.420392105657765),
  treeRow(RF, 'rand_forest', 200, 1117.7339092594782, 26.37426080866055),
  treeRow(BT, 'boost_tree', 50, 1472.138750398318, 23.493565585479395),
  treeRow(BT, 'boost_tree', 125, 1500.1115218795692, 25.78783756143331),
  treeRow(BT, 'boost_tree', 200, 1500.7990877558998, 25.956725871965478),
  rfFinalFit('Germany', 261.7882),
  rfFinalFit('Norway', 45.2556),
];

/** What the backend now returns for job 6282780d. */
const NESTED_WITH_SELECTIONS = {
  available: true,
  combinations: NESTED_ROWS,
  available_metrics: ['mae', 'mape', 'mda', 'r_squared', 'rmse', 'smape'],
  best_params: { trees: 200 },
  one_se_params: { trees: 50 },
  best_wflow_id: RF,
  one_se_wflow_id: RF,
  selections: [
    { wflow_id: RF, best_params: { trees: 200 }, one_se_params: { trees: 50 } },
    { wflow_id: BT, best_params: { trees: 50 }, one_se_params: { trees: 50 } },
  ],
};

/** The same run as stored before selections were recorded. */
const NESTED_LEGACY = {
  available: true,
  combinations: NESTED_ROWS,
  available_metrics: ['rmse'],
  best_params: { trees: 200 },
  one_se_params: { trees: 50 },
};

// ---------------------------------------------------------------
// Standard run c9d202bb (Norway, linear_reg + boost_tree), legacy shape
// ---------------------------------------------------------------

function linearRow(penalty: number, mixture: number, mean: number, std: number) {
  return {
    params: { penalty, mixture, trees: null },
    metric: 'rmse',
    mean,
    std,
    n: 3,
    wflow_id: LR,
    model: 'linear_reg',
    source: 'tuning',
    split: null,
  };
}

function boostRow(trees: number, mean: number, std: number) {
  return {
    params: { penalty: null, mixture: null, trees },
    metric: 'rmse',
    mean,
    std,
    n: 3,
    wflow_id: BT,
    model: 'boost_tree',
    source: 'tuning',
    split: null,
  };
}

const P_MID = 0.03162277660168379;

const STANDARD_LEGACY = {
  available: true,
  combinations: [
    linearRow(0.001, 0.0, 41.9978, 6.6076),
    linearRow(0.001, 0.5, 41.9962, 6.6043),
    linearRow(0.001, 1.0, 41.9962, 6.6043),
    linearRow(P_MID, 0.0, 41.9977, 6.6076),
    linearRow(P_MID, 0.5, 41.995, 6.6036),
    linearRow(P_MID, 1.0, 41.9955, 6.6043),
    linearRow(1.0, 0.0, 41.9972, 6.6071),
    linearRow(1.0, 0.5, 42.0142, 6.6008),
    linearRow(1.0, 1.0, 41.9926, 6.6063),
    boostRow(50, 48.314, 17.6044),
    boostRow(125, 48.3711, 17.6969),
    boostRow(200, 48.3712, 17.6979),
  ],
  available_metrics: ['rmse'],
  best_params: { penalty: 1.0, mixture: 1.0 },
  one_se_params: { penalty: 0.001, mixture: 0.0 },
};

// ---------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------

interface Trace {
  name?: string;
  x?: number[];
  y?: number[];
  type?: string;
}

function tracesIn(figure: HTMLElement): Trace[] {
  const node = within(figure).getByTestId('safeplot');
  return JSON.parse(node.getAttribute('data-traces') ?? '[]');
}

function trace(traces: Trace[], name: RegExp): Trace | undefined {
  return traces.find((t) => name.test(t.name ?? ''));
}

function figureByCaption(caption: RegExp): HTMLElement {
  const figures = screen.getAllByRole('figure');
  const match = figures.find((f) => caption.test(f.querySelector('figcaption')?.textContent ?? ''));
  expect(match, `no panel captioned ${caption}`).toBeDefined();
  return match as HTMLElement;
}

function captions(): string[] {
  return screen.queryAllByRole('figure').map((f) => f.querySelector('figcaption')?.textContent ?? '');
}

async function renderLandscape(landscape: unknown, param: string) {
  fetchApiMock.mockResolvedValue(landscape);
  render(<TuningExplorer />);
  await screen.findByText('Hyperparameter Tuning Results');
  fireEvent.change(screen.getByRole('combobox', { name: 'Parameter to plot' }), { target: { value: param } });
}

function chooseFacet(label: string) {
  const control = screen.getByRole('combobox', { name: 'Facet by' });
  const option = within(control).getByRole('option', { name: label }) as HTMLOptionElement;
  fireEvent.change(control, { target: { value: option.value } });
}

/** Traces of the most recent unfaceted scatter for `param`. */
function lastScatter(param: string): Trace[] {
  const plots = recorded.filter(
    (p) => (p.layout.title as { text?: string } | undefined)?.text === `${param} vs RMSE`,
  );
  expect(plots.length, `no unfaceted ${param} scatter was drawn`).toBeGreaterThan(0);
  return plots[plots.length - 1].data as Trace[];
}

function allX(traces: Trace[]): number[] {
  return traces.flatMap((t) => t.x ?? []);
}

beforeEach(() => {
  fetchApiMock.mockReset();
  recorded.length = 0;
});

// ---------------------------------------------------------------
// Best / 1-SE markers
// ---------------------------------------------------------------

describe('Best and 1-SE markers follow the workflow that selected them', () => {
  it('marks each workflow panel with its own best, not the first workflow\'s values', async () => {
    await renderLandscape(NESTED_WITH_SELECTIONS, 'trees');
    chooseFacet('Workflow');

    // boost_tree's lowest rmse is trees=50; trees=200 is its worst.
    const bt = tracesIn(figureByCaption(new RegExp(`${BT} · tuning resamples`)));
    expect(trace(bt, /^Best/)).toMatchObject({ x: [50], y: [1472.138750398318] });
    expect(trace(bt, /^Best/)?.name).toBe('Best');
    // Its 1-SE pick is the same row, so it carries the Best marker only.
    expect(trace(bt, /1-SE/)).toBeUndefined();
    expect(trace(bt, /^Configurations/)?.x).toEqual([125, 200]);

    const rf = tracesIn(figureByCaption(new RegExp(`${RF} · tuning resamples`)));
    expect(trace(rf, /^Best/)).toMatchObject({ x: [200], y: [1117.7339092594782] });
    expect(trace(rf, /1-SE/)).toMatchObject({ x: [50], y: [1120.7406205279929] });

    // Final-fit scores are not tuning candidates and are never starred.
    const rfFinal = tracesIn(figureByCaption(new RegExp(`${RF} · final fit`)));
    expect(trace(rfFinal, /^Best/)).toBeUndefined();
    expect(trace(rfFinal, /1-SE/)).toBeUndefined();
  });

  it('names the markers per workflow when one chart holds several workflows', async () => {
    await renderLandscape(NESTED_WITH_SELECTIONS, 'trees');
    const best = trace(lastScatter('trees'), /^Best/);
    expect(best?.name).toBe('Best (per workflow)');
    expect([...(best?.y ?? [])].sort((a, b) => a - b)).toEqual([1117.7339092594782, 1472.138750398318]);
  });

  it('scopes a top-level pick to the workflow the backend names', async () => {
    const { selections: _selections, ...topLevelOnly } = NESTED_WITH_SELECTIONS;
    await renderLandscape(topLevelOnly, 'trees');
    chooseFacet('Workflow');

    const bt = tracesIn(figureByCaption(new RegExp(`${BT} · tuning resamples`)));
    expect(trace(bt, /^Best/)).toBeUndefined();
    expect(trace(bt, /1-SE/)).toBeUndefined();
    expect(trace(bt, /^Configurations/)?.x).toEqual([50, 125, 200]);

    const rf = tracesIn(figureByCaption(new RegExp(`${RF} · tuning resamples`)));
    expect(trace(rf, /^Best/)).toMatchObject({ x: [200], y: [1117.7339092594782] });
    expect(trace(rf, /1-SE/)).toMatchObject({ x: [50] });
  });

  it('marks nothing when a stored pick names no workflow and two workflows share its values', async () => {
    await renderLandscape(NESTED_LEGACY, 'trees');
    chooseFacet('Workflow');

    const bt = tracesIn(figureByCaption(new RegExp(`${BT} · tuning resamples`)));
    expect(trace(bt, /^Best/)).toBeUndefined();
    expect(allX(bt).sort((a, b) => a - b)).toEqual([50, 125, 200]);
    for (const figure of screen.getAllByRole('figure')) {
      expect(trace(tracesIn(figure), /^Best|1-SE/)).toBeUndefined();
    }
    // The 1-SE card needs to know which row it describes; here it cannot.
    expect(screen.queryByText('1-SE Rule Configuration')).not.toBeInTheDocument();
  });

  it('marks a stored pick that matches a single row, ignoring null parameters', async () => {
    await renderLandscape(STANDARD_LEGACY, 'mixture');
    const traces = lastScatter('mixture');
    expect(trace(traces, /^Best/)).toMatchObject({ name: 'Best', x: [1], y: [41.9926] });
    expect(trace(traces, /1-SE/)).toMatchObject({ x: [0], y: [41.9978] });
  });
});

// ---------------------------------------------------------------
// Missing parameter values
// ---------------------------------------------------------------

describe('rows without the plotted parameter are missing, not zero', () => {
  it('does not draw another workflow\'s rows at zero on the unfaceted chart', async () => {
    await renderLandscape(STANDARD_LEGACY, 'mixture');
    const traces = lastScatter('mixture');
    const ys = traces.flatMap((t) => t.y ?? []);
    expect(ys).toHaveLength(9);
    expect(ys.every((y) => y < 43)).toBe(true); // boost_tree rows sit at 48.3
  });

  it('gives a workflow without the parameter no panel and names it under the grid', async () => {
    await renderLandscape(STANDARD_LEGACY, 'mixture');
    chooseFacet('Workflow');
    expect(captions()).toEqual([`Workflow: ${LR} · tuning resamples · 9 configurations`]);
    expect(
      screen.getByText(
        `No mixture values, so not shown: Workflow: ${BT} · tuning resamples (3 configurations).`,
      ),
    ).toBeInTheDocument();

    fireEvent.change(screen.getByRole('combobox', { name: 'Parameter to plot' }), { target: { value: 'trees' } });
    expect(captions()).toEqual([`Workflow: ${BT} · tuning resamples · 3 configurations`]);
    const bt = tracesIn(figureByCaption(new RegExp(BT)));
    expect(allX(bt).sort((a, b) => a - b)).toEqual([50, 125, 200]);
    expect(
      screen.getByText(
        `No trees values, so not shown: Workflow: ${LR} · tuning resamples (9 configurations).`,
      ),
    ).toBeInTheDocument();
  });

  it('names workflows with no per-group rows and final fits that did not use the tuned value', async () => {
    await renderLandscape(NESTED_WITH_SELECTIONS, 'trees');
    chooseFacet('Group');
    // boost_tree has only pooled tuning rows for trees.
    expect(
      screen.getByText(`No per-group trees values, so only in the pooled tuning panel: ${BT}.`),
    ).toBeInTheDocument();
    // rand_forest's per-group final fits carry trees=500; its tuner picked 200.
    expect(
      screen.getByText(
        'Final-fit panels plot the trees each fitted model used, not the tuned value: ' +
          `${RF} final fits used 500; its tuner selected 200.`,
      ),
    ).toBeInTheDocument();

    // Workflow facet: the final-fit gap is still named; the group note is not.
    chooseFacet('Workflow');
    expect(screen.queryByText(/No per-group trees values/)).not.toBeInTheDocument();
    expect(screen.getByText(/final fits used 500; its tuner selected 200/)).toBeInTheDocument();
  });

  it('counts only the plotted rows in a panel caption', async () => {
    await renderLandscape(NESTED_WITH_SELECTIONS, 'min_n');
    chooseFacet('Group');
    expect(captions()).toEqual([
      'Group: Germany · final fit, test split · 1 configuration',
      'Group: Norway · final fit, test split · 1 configuration',
    ]);
    expect(
      screen.getByText(
        'No min_n values, so not shown: Group: all groups (pooled tuning) · tuning resamples (6 configurations).',
      ),
    ).toBeInTheDocument();
  });
});

// ---------------------------------------------------------------
// Parameter importance
// ---------------------------------------------------------------

function importanceBars(): { y: string[]; x: number[]; cliponaxis?: boolean } {
  const plots = recorded.filter(
    (p) => (p.layout.title as { text?: string } | undefined)?.text === 'Parameter Importance (% variance explained)',
  );
  expect(plots.length).toBeGreaterThan(0);
  return plots[plots.length - 1].data[0] as { y: string[]; x: number[]; cliponaxis?: boolean };
}

describe('parameter importance is a share of variance', () => {
  it('scores each parameter on the rows that have it, within 0-100%', async () => {
    await renderLandscape(STANDARD_LEGACY, 'trees');
    const bars = importanceBars();
    for (const value of bars.x) {
      expect(value).toBeGreaterThan(0);
      expect(value).toBeLessThanOrEqual(100);
    }
    // penalty and mixture each repeat every value across the 9 linear_reg rows.
    expect([...bars.y].sort()).toEqual(['mixture', 'penalty']);
    // The value labels may run past the axis instead of being cut off.
    expect(bars.cliponaxis).toBe(false);
  });

  it('reports a parameter with one row per value as not estimable, not 100%', async () => {
    await renderLandscape(STANDARD_LEGACY, 'trees');
    // Each of the three boost_tree rows has its own trees value: the
    // between-value share is 1 whatever the rmse values are.
    expect(importanceBars().y).not.toContain('trees');
    expect(screen.getByText(/^Not estimable: trees\./)).toBeInTheDocument();
  });

  it('shows only the note when no parameter can be estimated', async () => {
    const boostOnly = {
      ...STANDARD_LEGACY,
      combinations: STANDARD_LEGACY.combinations.filter((c) => c.wflow_id === BT),
      best_params: { trees: 50 },
      one_se_params: null,
    };
    await renderLandscape(boostOnly, 'trees');
    expect(screen.getByText('Parameter Importance')).toBeInTheDocument();
    expect(screen.getByText(/^Not estimable: trees\./)).toBeInTheDocument();
    expect(
      recorded.some(
        (p) => (p.layout.title as { text?: string } | undefined)?.text === 'Parameter Importance (% variance explained)',
      ),
    ).toBe(false);
  });

  it('uses tuning rows only, so final-fit-only parameters score nothing', async () => {
    await renderLandscape(NESTED_WITH_SELECTIONS, 'trees');
    const bars = importanceBars();
    expect(bars.y).toEqual(['trees']);
    // Between-level share of the six tuning means for trees = 50 / 125 / 200.
    const rows = NESTED_ROWS.slice(0, 6);
    const mean = rows.reduce((s, r) => s + r.mean, 0) / rows.length;
    const total = rows.reduce((s, r) => s + (r.mean - mean) ** 2, 0);
    const between = [50, 125, 200].reduce((s, t) => {
      const level = rows.filter((r) => r.params.trees === t).map((r) => r.mean);
      const m = level.reduce((a, b) => a + b, 0) / level.length;
      return s + level.length * (m - mean) ** 2;
    }, 0);
    expect(bars.x[0]).toBeCloseTo((between / total) * 100, 6);
  });
});

// ---------------------------------------------------------------
// Parallel coordinates
// ---------------------------------------------------------------

interface Dimension {
  label: string;
  ticktext?: string[];
  tickformat?: string;
}

function lastParcoords(): { trace: Record<string, unknown>; layout: Record<string, unknown> } {
  const plots = recorded.filter((p) => p.data.some((t) => t.type === 'parcoords'));
  expect(plots.length).toBeGreaterThan(0);
  const plot = plots[plots.length - 1];
  return { trace: plot.data[0], layout: plot.layout };
}

describe('parallel coordinates labels', () => {
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('rounds long parameter values and labels rows without a value n/a', async () => {
    await renderLandscape(STANDARD_LEGACY, 'trees');
    fireEvent.click(screen.getByRole('button', { name: /Parallel/ }));
    const dims = lastParcoords().trace.dimensions as Dimension[];
    const penalty = dims.find((d) => d.label === 'penalty');
    expect(penalty?.ticktext).toEqual(['0.001', '0.03162', '1', 'n/a']);
    const mixture = dims.find((d) => d.label === 'mixture');
    expect(mixture?.ticktext).toEqual(['0', '0.5', '1', 'n/a']);
    const rmse = dims.find((d) => d.label === 'RMSE');
    expect(rmse?.tickformat).toBe('.4~g');
  });

  it('moves the title out of the chart and drops the colourbar in a narrow container', async () => {
    vi.spyOn(HTMLElement.prototype, 'getBoundingClientRect').mockReturnValue({
      width: 358,
      height: 450,
      top: 0,
      left: 0,
      right: 358,
      bottom: 450,
      x: 0,
      y: 0,
      toJSON: () => ({}),
    } as DOMRect);
    await renderLandscape(STANDARD_LEGACY, 'trees');
    fireEvent.click(screen.getByRole('button', { name: /Parallel/ }));

    const { trace: parcoords, layout } = lastParcoords();
    expect(layout).not.toHaveProperty('title');
    expect((layout.margin as { t: number }).t).toBeGreaterThanOrEqual(64);
    expect((parcoords.line as { showscale: boolean }).showscale).toBe(false);
    expect(screen.getByText('Parallel Coordinates: All Parameters + Metric')).toBeInTheDocument();
  });

  it('keeps the in-chart title and colourbar at desktop width', async () => {
    await renderLandscape(STANDARD_LEGACY, 'trees');
    fireEvent.click(screen.getByRole('button', { name: /Parallel/ }));
    const { trace: parcoords, layout } = lastParcoords();
    expect((layout.title as { text: string }).text).toBe('Parallel Coordinates: All Parameters + Metric');
    expect((parcoords.line as { showscale: boolean }).showscale).toBe(true);
  });
});
