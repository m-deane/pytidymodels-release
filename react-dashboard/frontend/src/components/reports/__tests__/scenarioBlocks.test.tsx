/**
 * Forecast and scenario blocks: what the Forecast, What-If and Optimise tabs
 * hold for the open run is copied into the report as a tile.
 */
import { beforeEach, describe, expect, it, vi } from 'vitest';
import { act, fireEvent, render, screen, waitFor, within } from '@testing-library/react';
import '@testing-library/jest-dom';

vi.mock('../../charts/SafePlot', async () => (await import('./plotMock')).safePlotModule());
vi.mock('../../../api/whatif', async (importOriginal) => {
  const actual = await importOriginal<typeof import('../../../api/whatif')>();
  return { ...actual, getFeatureMetadata: vi.fn(), whatIfPredict: vi.fn() };
});

import { getFeatureMetadata, whatIfPredict, type OptimizeResponse } from '../../../api/whatif';
import { TileGrid } from '../TileGrid';
import { ReportTile } from '../ReportTile';
import {
  MAX_FORECAST_ROWS,
  MAX_HISTORY_ROWS,
  asScenarioBlock,
  blockFacts,
  blockNotes,
  blockTable,
  captureWhatIfBlock,
  forecastBlock,
  optimiseBlock,
  scenarioSources,
} from '../scenarioBlocks';
import { useReportTileStore } from '../../../store/reportTileStore';
import { useResultsStore } from '../../../store/resultsStore';
import {
  DEFAULT_FORECAST_SESSION,
  resetScenarioSessions,
  scoringKey,
  useScenarioSessionStore,
  type ForecastSession,
  type OptimiseSession,
} from '../../../store/scenarioSessionStore';
import type { ForecastResult } from '../../../types';
import type { WorkflowResult } from '../../../types/modelResults';
import { drawnPlots } from './plotMock';

const NOW = new Date('2026-12-03T10:15:00Z');
const JOB = 'job-1';

const FORECAST: ForecastResult = {
  dates: ['2026-01-01', '2026-02-01', '2026-03-01'],
  predictions: [101.5, 102.25, 103],
  lower: [95, 96, 97],
  upper: [108, 109, 110],
  model_id: 'lm',
  horizon: 3,
  frequency: 'MS',
  historical_dates: ['2025-11-01', '2025-12-01'],
  historical_values: [99, 100],
  coverage: 0.9,
  outcome: 'refinery_kbd',
};
const forecastSession = (over: Partial<ForecastSession> = {}): ForecastSession => ({
  ...DEFAULT_FORECAST_SESSION,
  modelId: 'lm',
  result: FORECAST,
  ...over,
});

const OPTIMISED: OptimizeResponse = {
  best_inputs: { brent: 88.5, region: 'north' },
  predicted: 540,
  baseline_predicted: 520,
  improvement: 20,
  history: [],
  n_evals: 40,
  converged: true,
  method: 'L-BFGS-B',
  warnings: ['Most inputs sit on a bound.'],
  sign_check: [],
  model_id: 'lm',
};
const optimiseSession = (over: Partial<OptimiseSession> = {}): OptimiseSession => ({
  usableKey: 'brent|region',
  drafts: {},
  objective: 'maximize',
  target: '',
  constraintVar: '',
  constraintUb: '',
  integers: {},
  result: OPTIMISED,
  resultVars: { brent: { low: 60, high: 90 }, region: { levels: ['north', 'south'] } },
  ...over,
});

const META = {
  features: [
    { name: 'brent', type: 'numeric' as const, min: 30, max: 130, mean: 75, percentiles: { p25: 60, p50: 75.12, p75: 90 } },
    { name: 'wti', type: 'numeric' as const, min: 20, max: 120, mean: 65, percentiles: { p25: 50, p50: 64.5, p75: 80 } },
  ],
  outcome: 'refinery_kbd',
  date_column: null,
  model_id: 'lm',
};
const SCORED = {
  prediction: 500,
  prediction_lower: 480,
  prediction_upper: 520,
  baseline_prediction: 520,
  delta: -20,
  features_used: {},
  model_id: 'lm',
};

beforeEach(() => {
  resetScenarioSessions();
  vi.mocked(getFeatureMetadata).mockReset().mockResolvedValue(META);
  vi.mocked(whatIfPredict).mockReset().mockResolvedValue(SCORED);
  act(() => {
    useResultsStore.getState().clearResults();
    useReportTileStore.getState().applyTemplate('blank');
  });
});

describe('scenarioSources', () => {
  it('says what to do first for each block the run cannot give yet', () => {
    const empty = useScenarioSessionStore.getState();
    expect(scenarioSources(empty, null).every((s) => !s.available && s.reason === 'Open a run first.')).toBe(true);
    expect(scenarioSources(empty, JOB).map((s) => [s.kind, s.available, s.reason])).toEqual([
      ['forecast', false, 'Run a forecast on the Forecast tab first.'],
      ['whatif', false, 'Change an input on the What-If tab first.'],
      ['optimise', false, 'Run an optimisation on the Optimise tab first.'],
    ]);
  });

  it('offers a block once its tab holds work for this run, and not for another run', () => {
    const store = useScenarioSessionStore.getState();
    store.patchForecast(JOB, forecastSession());
    store.setWhatIfValue(scoringKey(JOB, 'lm'), 'brent', 80);
    store.saveOptimise(scoringKey('other-job', 'lm'), optimiseSession());
    const sources = scenarioSources(useScenarioSessionStore.getState(), JOB);
    expect(sources.map((s) => s.available)).toEqual([true, true, false]);
  });
});

describe('forecastBlock', () => {
  it('copies the forecast, its interval and its history', () => {
    const block = forecastBlock(JOB, forecastSession({ group: 'Denmark' }), NOW)!;
    expect(block).toMatchObject({
      kind: 'forecast',
      jobId: JOB,
      modelId: 'lm',
      group: 'Denmark',
      outcome: 'refinery_kbd',
      horizon: 3,
      coverage: 0.9,
      heldLast: false,
      dates: FORECAST.dates,
      predictions: FORECAST.predictions,
      lower: [95, 96, 97],
      history: { dates: ['2025-11-01', '2025-12-01'], values: [99, 100] },
      rowsLeftOut: 0,
      capturedAt: NOW.toISOString(),
    });
    expect(blockFacts(block)).toEqual([
      ['Outcome', 'refinery_kbd'],
      ['Periods ahead', '3'],
      ['From', '2026-01-01'],
      ['To', '2026-03-01'],
      ['Interval', '90% coverage'],
    ]);
    const table = blockTable(block);
    expect(table.columns).toEqual(['Date', 'Forecast', 'Lower', 'Upper']);
    expect(table.rows).toHaveLength(3);
    expect(table.rows[0][0]).toBe('2026-01-01');
    expect(table.note).toBeNull();
  });

  it('is null without a forecast, and labels a held-last forecast as a scenario', () => {
    expect(forecastBlock(JOB, undefined, NOW)).toBeNull();
    expect(forecastBlock(JOB, forecastSession({ result: null }), NOW)).toBeNull();
    const held = forecastBlock(JOB, forecastSession({ resultHeldLast: true }), NOW)!;
    expect(blockNotes(held)[0]).toMatch(/^Scenario: each predictor is held at its last value/);
    expect(blockNotes(held).at(-1)).toMatch(/Copied into the report on .*from model lm/);
  });

  it('keeps a bounded number of rows and says how many were left out', () => {
    const n = MAX_FORECAST_ROWS + 25;
    const h = MAX_HISTORY_ROWS + 40;
    const long: ForecastResult = {
      ...FORECAST,
      dates: Array.from({ length: n }, (_, i) => `d${i}`),
      predictions: Array.from({ length: n }, (_, i) => i),
      lower: undefined,
      upper: undefined,
      historical_dates: Array.from({ length: h }, (_, i) => `h${i}`),
      historical_values: Array.from({ length: h }, (_, i) => i),
    };
    const block = forecastBlock(JOB, forecastSession({ result: long }), NOW)!;
    expect(block.dates).toHaveLength(MAX_FORECAST_ROWS);
    expect(block.rowsLeftOut).toBe(25);
    expect(block.history.dates).toHaveLength(MAX_HISTORY_ROWS);
    expect(block.history.dates.at(-1)).toBe(`h${h - 1}`);
    expect(blockTable(block).columns).toEqual(['Date', 'Forecast']);
    expect(blockTable(block).note).toBe('25 later forecast rows are not in this block.');
  });
});

describe('optimiseBlock', () => {
  it('copies the recommended inputs with the range each was searched over', () => {
    const block = optimiseBlock(JOB, scoringKey(JOB, 'lm', 'Denmark'), optimiseSession(), NOW)!;
    expect(block).toMatchObject({ kind: 'optimise', modelId: 'lm', group: 'Denmark', predicted: 540, converged: true });
    expect(blockTable(block).rows).toEqual([
      ['brent', '88.50', '60.00 to 90.00'],
      ['region', 'north', 'north, south'],
    ]);
    expect(blockFacts(block)).toContainEqual(['Goal', 'Maximise the prediction']);
    expect(blockFacts(block)).toContainEqual(['Change from baseline', '+20.00']);
    expect(blockNotes(block)[0]).toBe('Most inputs sit on a bound.');
    expect(optimiseBlock(JOB, scoringKey(JOB, 'lm'), optimiseSession({ result: null }), NOW)).toBeNull();
  });
});

describe('captureWhatIfBlock', () => {
  it('scores the kept changes over the baseline once and lists only what changed', async () => {
    const block = (await captureWhatIfBlock(JOB, scoringKey(JOB, 'lm'), { brent: 80.27, gone: 1 }, NOW))!;
    expect(vi.mocked(whatIfPredict)).toHaveBeenCalledTimes(1);
    expect(vi.mocked(whatIfPredict).mock.calls[0][0]).toMatchObject({
      workflow_id: JOB,
      model_id: 'lm',
      features: { brent: 80.27, wti: 64.5 },
      baseline_features: { brent: 75.12, wti: 64.5 },
    });
    expect(block.changes).toEqual([{ name: 'brent', baseline: '75.12', value: '80.27' }]);
    expect(blockFacts(block)).toEqual([
      ['Outcome', 'refinery_kbd'],
      ['Scenario prediction', '500.00'],
      ['95% interval', '480.00 to 520.00'],
      ['Baseline prediction', '520.00'],
      ['Change from baseline', '-20.00'],
    ]);
  });

  it('is null, with nothing scored, when no kept value differs from the baseline', async () => {
    expect(await captureWhatIfBlock(JOB, scoringKey(JOB, 'lm'), {}, NOW)).toBeNull();
    expect(await captureWhatIfBlock(JOB, scoringKey(JOB, 'lm'), { brent: 75.12 }, NOW)).toBeNull();
    expect(vi.mocked(whatIfPredict)).not.toHaveBeenCalled();
  });
});

describe('asScenarioBlock', () => {
  it('accepts a captured block and refuses anything malformed', () => {
    const block = forecastBlock(JOB, forecastSession(), NOW)!;
    expect(asScenarioBlock(JSON.parse(JSON.stringify(block)))).toEqual(block);
    expect(asScenarioBlock(null)).toBeNull();
    expect(asScenarioBlock({ kind: 'forecast', jobId: JOB, capturedAt: 'x', dates: ['a'], predictions: [] })).toBeNull();
    expect(asScenarioBlock({ kind: 'other', jobId: JOB, capturedAt: 'x' })).toBeNull();
  });
});

describe('scenario tile', () => {
  const handlers = { onRemove: vi.fn(), onResize: vi.fn(), onEdit: vi.fn() };

  it('shows the forecast as a chart, its facts and its rows', () => {
    const block = forecastBlock(JOB, forecastSession(), NOW)!;
    const { container } = render(
      <ReportTile tile={{ id: 't1', type: 'scenario', title: 'Forecast', config: { scenario: block }, size: 'large' }} {...handlers} />,
    );
    const shown = screen.getByTestId('scenario-block');
    expect(shown).toHaveAttribute('data-scenario-kind', 'forecast');
    expect(within(shown).getByText('refinery_kbd')).toBeInTheDocument();
    expect(within(shown).getAllByRole('row')).toHaveLength(4);
    const [plot] = drawnPlots(container);
    expect(plot.data.some((trace) => JSON.stringify(trace.y) === JSON.stringify(FORECAST.predictions))).toBe(true);
    expect(container.querySelector('[data-report-tile="t1"] [data-report-tile-content]')).not.toBeNull();
  });

  it('says so when the stored block cannot be read', () => {
    render(
      <ReportTile tile={{ id: 't2', type: 'scenario', title: 'Forecast', config: { scenario: { kind: 'forecast' } }, size: 'large' }} {...handlers} />,
    );
    expect(screen.getByTestId('scenario-missing')).toBeInTheDocument();
    expect(screen.queryByTestId('scenario-block')).toBeNull();
  });
});

describe('Add Tile menu: blocks from this run', () => {
  function openRun() {
    act(() => {
      const store = useResultsStore.getState();
      store.addResult({
        id: JOB,
        jobId: JOB,
        name: 'Run',
        timestamp: new Date(),
        outputs: [],
        coefficients: [],
        stats: [],
        modelStats: [{ model_id: 'lm', model: 'linear_reg', wflow_id: 'w1', test_rmse: 1 }],
        config: { cvFolds: 5, tuningMethod: 'grid', metrics: ['rmse'] },
        filterOptions: { workflows: ['w1'], groups: [], models: ['lm'], modelTypes: [], modelGroups: [], splits: ['test'] },
      } as unknown as WorkflowResult);
      store.setActiveResult(JOB);
    });
  }
  const openMenu = () => fireEvent.click(screen.getAllByRole('button', { name: /Add (Your First )?Tile/ })[0]);

  it('offers nothing until a tab holds work, with the reason on each item', () => {
    openRun();
    render(<TileGrid />);
    openMenu();
    for (const kind of ['forecast', 'whatif', 'optimise']) {
      expect(screen.getByTestId(`add-scenario-${kind}`)).toBeDisabled();
    }
    expect(screen.getByTestId('add-scenario-forecast')).toHaveTextContent('Run a forecast on the Forecast tab first.');
  });

  it('adds the forecast, the optimisation and the What-If scenario of this run as tiles', async () => {
    openRun();
    act(() => {
      const store = useScenarioSessionStore.getState();
      store.patchForecast(JOB, forecastSession({ resultHeldLast: true }));
      store.saveOptimise(scoringKey(JOB, 'lm'), optimiseSession());
      store.setWhatIfValue(scoringKey(JOB, 'lm'), 'brent', 80.27);
    });
    render(<TileGrid />);

    openMenu();
    fireEvent.click(screen.getByTestId('add-scenario-forecast'));
    await waitFor(() => expect(useReportTileStore.getState().tiles).toHaveLength(1));
    openMenu();
    fireEvent.click(screen.getByTestId('add-scenario-optimise'));
    await waitFor(() => expect(useReportTileStore.getState().tiles).toHaveLength(2));
    openMenu();
    fireEvent.click(screen.getByTestId('add-scenario-whatif'));
    await waitFor(() => expect(useReportTileStore.getState().tiles).toHaveLength(3));

    const tiles = useReportTileStore.getState().tiles;
    expect(tiles.map((t) => [t.type, t.title])).toEqual([
      ['scenario', 'Scenario Forecast'],
      ['scenario', 'Optimisation Result'],
      ['scenario', 'What-If Scenario'],
    ]);
    expect(tiles.map((t) => (t.config.scenario as { kind: string }).kind)).toEqual(['forecast', 'optimise', 'whatif']);
    const kinds = screen.getAllByTestId('scenario-block').map((el) => el.getAttribute('data-scenario-kind'));
    expect(kinds).toEqual(['forecast', 'optimise', 'whatif']);

    // The block is a copy: a later forecast on the tab does not change the tile.
    act(() => useScenarioSessionStore.getState().patchForecast(JOB, { result: null }));
    expect((useReportTileStore.getState().tiles[0].config.scenario as { dates: string[] }).dates).toEqual(FORECAST.dates);
  });
});
