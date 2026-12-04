/**
 * E1 — the Forecast dashboard route is wired and ForecastTab mounts the
 * (previously orphaned) ForecastPanel.
 *
 * Covers the nav/route registration (deep-link round-trip + tab id set) and the
 * mount itself: a server-backed run renders the panel; the no-run and
 * imported-result cases fall through to guided empty states. Only the forecast
 * API boundary and the Plotly runtime are mocked.
 */

import { describe, it, expect, vi, beforeEach } from 'vitest';
import { render, screen, fireEvent, waitFor } from '@testing-library/react';
import '@testing-library/jest-dom';

// framer-motion (used by EmptyState) — stub to plain nodes, dropping motion-only props.
const MOTION_ONLY_PROPS = new Set(['initial', 'animate', 'exit', 'transition', 'variants']);
vi.mock('framer-motion', () => ({
  motion: new Proxy(
    {},
    {
      get: () =>
        ({ children, ...props }: Record<string, unknown> & { children?: React.ReactNode }) => {
          const domProps = Object.fromEntries(
            Object.entries(props).filter(([k]) => !MOTION_ONLY_PROPS.has(k)),
          );
          return <div {...domProps}>{children}</div>;
        },
    },
  ),
  AnimatePresence: ({ children }: { children: React.ReactNode }) => <>{children}</>,
}));

// Forecast API boundary (getForecastFrequencies is called on panel mount).
const getForecastFrequenciesMock = vi.fn();
const generateForecastMock = vi.fn();
const previewHorizonMock = vi.fn();
const getForecastInputsMock = vi.fn();
vi.mock('../../../api/forecast', () => ({
  getForecastFrequencies: () => getForecastFrequenciesMock(),
  generateForecast: (req: unknown) => generateForecastMock(req),
  previewHorizon: (req: unknown) => previewHorizonMock(req),
  getForecastInputs: (req: unknown) => getForecastInputsMock(req),
}));

// Plotly runtime — stub.
vi.mock('react-plotly.js', () => ({
  __esModule: true,
  default: () => <div data-testid="plotly-chart" />,
}));

// resultsStore — the active result drives which branch renders. The tab reads
// it through the shared scoring context, which calls the store with and
// without a selector and expects a `stats` list on the result.
let activeResult: { jobId?: string; id?: string } | undefined;
const withStats = new WeakMap<object, object>();
function storeState() {
  return {
    getActiveResult: () => {
      if (!activeResult) return undefined;
      if (!withStats.has(activeResult)) withStats.set(activeResult, { stats: [], ...activeResult });
      return withStats.get(activeResult);
    },
    getRankedModels: () => [],
  };
}
vi.mock('../../../store/resultsStore', () => ({
  useResultsStore: (selector?: (s: ReturnType<typeof storeState>) => unknown) =>
    selector ? selector(storeState()) : storeState(),
}));

import { horizonFields } from '../../../api/forecastHorizon';
import { ForecastTab } from '../ForecastTab';
import { resetScenarioSessions } from '../../../store/scenarioSessionStore';
import { DASHBOARD_TABS } from '../../../store/navigationStore';
import { pathToLocation, locationToPath, locationToBreadcrumb } from '../../../navigation/routes';

describe('horizon field mapping', () => {
  it('sends integers as horizon and phrases as h', () => {
    expect(horizonFields('12')).toEqual({ horizon: 12 });
    expect(horizonFields('1 year')).toEqual({ h: '1 year' });
    expect(horizonFields('6 months')).toEqual({ h: '6 months' });
  });

  it('rejects an integer above 365 before it is sent', () => {
    expect(() => horizonFields('366')).toThrow(/365/);
  });
});

describe('E1 — Forecast dashboard route wiring', () => {
  it('registers "forecast" in the dashboard tab id set', () => {
    expect(DASHBOARD_TABS).toContain('forecast');
  });

  it('round-trips the /dashboard/forecast deep link', () => {
    expect(pathToLocation('/dashboard/forecast')).toEqual({
      mainSection: 'dashboard',
      dashboardTab: 'forecast',
    });
    expect(
      locationToPath({ mainSection: 'dashboard', workflowTab: 'data', dashboardTab: 'forecast' }),
    ).toBe('/dashboard/forecast');
    expect(
      locationToBreadcrumb({ mainSection: 'dashboard', workflowTab: 'data', dashboardTab: 'forecast' }),
    ).toEqual({ section: 'Dashboard', tab: 'Forecast' });
  });
});

describe('E1 — ForecastTab mounts ForecastPanel', () => {
  beforeEach(() => {
    getForecastFrequenciesMock.mockReset();
    generateForecastMock.mockReset();
    previewHorizonMock.mockReset();
    getForecastInputsMock.mockReset();
    // A model that forecasts from a horizon alone, unless a test says otherwise.
    getForecastInputsMock.mockResolvedValue({
      predictors: [],
      date_column: 'date',
      steps: 12,
      future_dates: [],
      last_values: {},
    });
    resetScenarioSessions();
    getForecastFrequenciesMock.mockResolvedValue([
      { id: 'auto', name: 'Auto', description: 'Automatically detect' },
    ]);
  });

  it('renders the ForecastPanel for a server-backed run', async () => {
    activeResult = { jobId: 'job-fc-1', id: 'job-fc-1' };
    render(<ForecastTab />);
    // Wait for the on-mount getForecastFrequencies() to settle (its option
    // appears) so the tree is stable before asserting the static controls.
    expect(await screen.findByText('Auto')).toBeInTheDocument();
    // The panel's generate control + horizon input prove it mounted.
    expect(screen.getByRole('button', { name: /Generate Forecast/i })).toBeInTheDocument();
    expect(screen.getByLabelText(/Horizon/i)).toBeInTheDocument();
    // The panel loaded its frequency list from the (mocked) endpoint.
    expect(getForecastFrequenciesMock).toHaveBeenCalledTimes(1);
  });

  it('shows a guided empty state when there is no completed run', () => {
    activeResult = undefined;
    render(<ForecastTab />);
    expect(screen.getByRole('heading', { name: 'No run loaded' })).toBeInTheDocument();
    expect(screen.getByRole('button', { name: 'Go to Build & Execute' })).toBeInTheDocument();
    expect(screen.queryByRole('button', { name: /Generate Forecast/i })).not.toBeInTheDocument();
  });

  it('sends modeltime conf_interval when a coverage is selected', async () => {
    activeResult = { jobId: 'job-fc-1', id: 'job-fc-1' };
    generateForecastMock.mockResolvedValue({
      dates: ['2020-02-01'],
      predictions: [1],
      model_id: 'linear',
      horizon: 12,
      frequency: 'auto',
      coverage: 0.95,
    });
    render(<ForecastTab />);
    expect(await screen.findByText('Auto')).toBeInTheDocument();
    fireEvent.change(screen.getByLabelText(/Interval coverage/i), { target: { value: '0.95' } });
    fireEvent.click(screen.getByRole('button', { name: /Generate Forecast/i }));
    await waitFor(() => {
      expect(generateForecastMock).toHaveBeenCalledWith(
        expect.objectContaining({
          workflow_id: 'job-fc-1',
          horizon: 12,
          conf_interval: 0.95,
        }),
      );
    });
    expect(await screen.findByTestId('forecast-coverage')).toHaveTextContent('Coverage: 95%');
  });

  it('sends a phrase horizon and conformal_split when intervals are on', async () => {
    activeResult = { jobId: 'job-fc-1', id: 'job-fc-1' };
    previewHorizonMock.mockResolvedValue({ steps: 366 });
    generateForecastMock.mockResolvedValue({
      dates: ['2024-01-01'],
      predictions: [1],
      lower: [0],
      upper: [2],
      model_id: 'linear',
      horizon: 366,
      frequency: 'auto',
      coverage: 0.95,
    });
    render(<ForecastTab />);
    expect(await screen.findByText('Auto')).toBeInTheDocument();
    fireEvent.change(screen.getByLabelText(/Horizon/i), { target: { value: '1 year' } });
    expect(await screen.findByTestId('forecast-step-preview')).toHaveTextContent('366 steps');
    fireEvent.change(screen.getByLabelText(/Interval coverage/i), { target: { value: '0.95' } });
    fireEvent.change(screen.getByLabelText(/Interval method/i), {
      target: { value: 'conformal_split' },
    });
    fireEvent.click(screen.getByRole('button', { name: /Generate Forecast/i }));
    await waitFor(() => {
      expect(generateForecastMock).toHaveBeenCalledWith(
        expect.objectContaining({
          workflow_id: 'job-fc-1',
          h: '1 year',
          conf_interval: 0.95,
          conf_method: 'conformal_split',
        }),
      );
    });
    const payload = generateForecastMock.mock.calls[0][0] as { horizon?: number };
    expect(payload.horizon).toBeUndefined();
    expect(await screen.findByTestId('forecast-intervals')).toHaveTextContent('Available');
  });

  it('marks the horizon of a returned forecast apart from the horizon preview', async () => {
    activeResult = { jobId: 'job-fc-1', id: 'job-fc-1' };
    generateForecastMock
      .mockRejectedValueOnce(
        new Error(
          'This model uses exogenous predictors (x1), so it needs a future value of each one for ' +
            'every date it forecasts. Supply future rows with the date and a column for each ' +
            'predictor, or switch to an autoregressive model (recursive_reg, arima_reg, prophet_reg).',
        ),
      )
      .mockResolvedValueOnce({
        dates: ['2020-02-01'],
        predictions: [1],
        model_id: 'linear',
        horizon: 12,
        frequency: 'auto',
      });
    render(<ForecastTab />);
    expect(await screen.findByText('Auto')).toBeInTheDocument();
    // The preview under the input reads "12 steps" before any forecast exists.
    expect(screen.getByTestId('forecast-step-preview')).toHaveTextContent('12 steps');
    expect(screen.queryByTestId('forecast-result-horizon')).not.toBeInTheDocument();

    // A refused request keeps the preview and renders no result.
    fireEvent.click(screen.getByRole('button', { name: /Generate Forecast/i }));
    const refusal = await screen.findByRole('alert');
    expect(refusal).toHaveTextContent('This model needs future predictor values');
    expect(refusal).toHaveTextContent('Hold each predictor at its last value');
    // Nothing of the request's field or endpoint names reaches the analyst.
    expect(refusal.textContent).not.toMatch(/new_data|\/api\//);
    expect(screen.getByTestId('forecast-step-preview')).toHaveTextContent('12 steps');
    expect(screen.queryByTestId('forecast-result-horizon')).not.toBeInTheDocument();

    fireEvent.click(await screen.findByRole('button', { name: /Generate Forecast/i }));
    expect(await screen.findByTestId('forecast-result-horizon')).toHaveTextContent(
      'Horizon: 12 steps',
    );
    expect(screen.queryByRole('alert')).not.toBeInTheDocument();
  });

  it('shows the backend message for an invalid horizon phrase', async () => {
    activeResult = { jobId: 'job-fc-1', id: 'job-fc-1' };
    previewHorizonMock.mockRejectedValue(
      new Error("unsupported horizon 'next spring'. Use a positive integer or a phrase such as '1 year'."),
    );
    render(<ForecastTab />);
    expect(await screen.findByText('Auto')).toBeInTheDocument();
    fireEvent.change(screen.getByLabelText(/Horizon/i), { target: { value: 'next spring' } });
    expect(await screen.findByRole('alert')).toHaveTextContent("unsupported horizon 'next spring'");
  });

  it('shows an import-specific empty state when the active result has no backend job', () => {
    activeResult = { id: 'import_123' }; // imported: no jobId
    render(<ForecastTab />);
    expect(screen.getByText('Forecasting needs a live run')).toBeInTheDocument();
    expect(screen.queryByRole('button', { name: /Generate Forecast/i })).not.toBeInTheDocument();
  });
});

describe('Forecast result: values, labels and what the model needs', () => {
  const INPUTS = {
    predictors: ['brent', 'dubai'],
    date_column: 'date',
    group_column: null,
    group: null,
    steps: 2,
    future_dates: ['2018-10-01', '2018-11-01'],
    last_date: '2018-09-01',
    last_values: { brent: 78.86, dubai: 77.02 },
  };
  const FORECAST = {
    dates: ['2018-10-01 00:00:00', '2018-11-01 00:00:00'],
    predictions: [505.25, 498.5],
    lower: [341.5, 330],
    upper: [666, 660.25],
    model_id: 'formula_1_linear_reg',
    horizon: 2,
    frequency: 'MS',
    coverage: 0.95,
    outcome: 'refinery_kbd',
  };

  beforeEach(() => {
    getForecastFrequenciesMock.mockReset();
    generateForecastMock.mockReset();
    previewHorizonMock.mockReset();
    getForecastInputsMock.mockReset();
    resetScenarioSessions();
    getForecastFrequenciesMock.mockResolvedValue([
      { id: 'auto', name: 'Auto', description: 'Automatically detect' },
    ]);
    activeResult = { jobId: 'job-fc-2', id: 'job-fc-2' };
  });

  it('says before a run how many future predictor values the model needs', async () => {
    getForecastInputsMock.mockResolvedValue(INPUTS);
    render(<ForecastTab />);
    // The frequency list arrives after mount; wait for it so the tree is stable.
    expect(await screen.findByText('Auto')).toBeInTheDocument();
    fireEvent.change(await screen.findByLabelText(/Horizon/i), { target: { value: '2' } });
    const notice = await screen.findByTestId('forecast-inputs-needed');
    expect(notice).toHaveTextContent(
      'This model needs future values of 2 predictors (brent, dubai): one value of each for each of the 2 forecast dates, 4 in all.',
    );
    expect(screen.getByRole('button', { name: /Download template CSV/i })).toBeInTheDocument();
    expect(getForecastInputsMock).toHaveBeenLastCalledWith(
      expect.objectContaining({ workflow_id: 'job-fc-2', horizon: 2 }),
    );
  });

  it('shows no such notice for a model that forecasts from a horizon alone', async () => {
    getForecastInputsMock.mockResolvedValue({ ...INPUTS, predictors: [], last_values: {} });
    render(<ForecastTab />);
    // The frequency list arrives after mount; wait for it so the tree is stable.
    expect(await screen.findByText('Auto')).toBeInTheDocument();
    await waitFor(() => expect(getForecastInputsMock).toHaveBeenCalled());
    expect(screen.queryByTestId('forecast-inputs-needed')).not.toBeInTheDocument();
  });

  it('sends the held rows and labels the result as a scenario', async () => {
    getForecastInputsMock.mockResolvedValue(INPUTS);
    generateForecastMock.mockResolvedValue(FORECAST);
    render(<ForecastTab />);
    // The frequency list arrives after mount; wait for it so the tree is stable.
    expect(await screen.findByText('Auto')).toBeInTheDocument();
    fireEvent.change(await screen.findByLabelText(/Horizon/i), { target: { value: '2' } });
    fireEvent.click(await screen.findByLabelText('Hold each predictor at its last value'));
    fireEvent.click(screen.getByRole('button', { name: /Generate Forecast/i }));
    await waitFor(() => expect(generateForecastMock).toHaveBeenCalledTimes(1));
    expect(generateForecastMock.mock.calls[0][0]).toMatchObject({
      horizon: 2,
      new_data: [
        { date: '2018-10-01', brent: 78.86, dubai: 77.02 },
        { date: '2018-11-01', brent: 78.86, dubai: 77.02 },
      ],
    });
    const note = await screen.findByTestId('forecast-scenario-note');
    expect(note).toHaveTextContent('Scenario: every predictor is held at its last observed value (2018-09-01)');
    expect(note).toHaveTextContent('not a forecast of the predictors');
  });

  it('shows the values as a table with a percentage coverage and the frequency found', async () => {
    getForecastInputsMock.mockResolvedValue({ ...INPUTS, predictors: [], last_values: {} });
    generateForecastMock.mockResolvedValue(FORECAST);
    render(<ForecastTab />);
    // The frequency list arrives after mount; wait for it so the tree is stable.
    expect(await screen.findByText('Auto')).toBeInTheDocument();
    fireEvent.click(await screen.findByRole('button', { name: /Generate Forecast/i }));
    const values = await screen.findByTestId('forecast-values');
    expect(values).toHaveTextContent('Forecast values: refinery_kbd');
    const rows = values.querySelectorAll('tbody tr');
    expect(rows).toHaveLength(2);
    expect(rows[0]).toHaveTextContent('2018-10-01');
    expect(rows[0]).toHaveTextContent('505.25');
    expect(rows[0]).toHaveTextContent('341.5');
    expect(rows[0]).toHaveTextContent('666');
    expect(screen.getByRole('button', { name: /Download CSV/i })).toBeInTheDocument();
    expect(screen.getByRole('button', { name: /^Copy$/i })).toBeInTheDocument();
    expect(screen.getByTestId('forecast-coverage')).toHaveTextContent('Coverage: 95%');
    expect(screen.getByTestId('forecast-frequency')).toHaveTextContent('Monthly (month start)');
    expect(screen.queryByText('auto')).not.toBeInTheDocument();
  });

  it('copies the table as tab-separated text', async () => {
    getForecastInputsMock.mockResolvedValue({ ...INPUTS, predictors: [], last_values: {} });
    generateForecastMock.mockResolvedValue(FORECAST);
    const writeText = vi.fn().mockResolvedValue(undefined);
    Object.defineProperty(navigator, 'clipboard', { value: { writeText }, configurable: true });
    render(<ForecastTab />);
    // The frequency list arrives after mount; wait for it so the tree is stable.
    expect(await screen.findByText('Auto')).toBeInTheDocument();
    fireEvent.click(await screen.findByRole('button', { name: /Generate Forecast/i }));
    fireEvent.click(await screen.findByRole('button', { name: /^Copy$/i }));
    await waitFor(() => expect(writeText).toHaveBeenCalledTimes(1));
    expect(writeText.mock.calls[0][0]).toBe(
      'date\tforecast\tlower\tupper\n2018-10-01\t505.25\t341.5\t666\n2018-11-01\t498.5\t330\t660.25',
    );
    expect(await screen.findByRole('status')).toHaveTextContent('Copied');
  });

  it('keeps the forecast, the settings and the uploaded file after leaving the tab', async () => {
    getForecastInputsMock.mockResolvedValue({ ...INPUTS, predictors: [], last_values: {} });
    generateForecastMock.mockResolvedValue(FORECAST);
    const first = render(<ForecastTab />);
    expect(await screen.findByText('Auto')).toBeInTheDocument();
    fireEvent.change(await screen.findByLabelText(/Horizon/i), { target: { value: '2' } });
    const csv = 'date,brent\n2018-10-01,80\n2018-11-01,81\n';
    const file = new File([csv], 'future.csv', { type: 'text/csv' });
    // jsdom's File has no text(); browsers do.
    Object.defineProperty(file, 'text', { value: () => Promise.resolve(csv) });
    fireEvent.change(screen.getByLabelText(/Future predictors/i), { target: { files: [file] } });
    expect(await screen.findByTestId('forecast-new-data-file')).toHaveTextContent('future.csv · 2 rows');
    fireEvent.click(screen.getByRole('button', { name: /Generate Forecast/i }));
    expect(await screen.findByTestId('forecast-values')).toBeInTheDocument();

    // Opening another dashboard tab unmounts this one.
    first.unmount();
    render(<ForecastTab />);
    // The frequency list arrives after mount; wait for it so the tree is stable.
    expect(await screen.findByText('Auto')).toBeInTheDocument();

    expect(await screen.findByTestId('forecast-values')).toHaveTextContent('505.25');
    expect(screen.getByLabelText(/Horizon/i)).toHaveValue('2');
    expect(screen.getByTestId('forecast-new-data-file')).toHaveTextContent('future.csv · 2 rows');
    expect(generateForecastMock).toHaveBeenCalledTimes(1);
  });
});
