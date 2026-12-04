/**
 * U35 — Forecast picks and names models the way What-If and Optimise do.
 *
 * The results store, the scoring context and the pickers are real; only the
 * forecast API boundary and the Plotly runtime are replaced.
 */
import { describe, it, expect, vi, beforeEach } from 'vitest';
import { cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react';
import '@testing-library/jest-dom';

const getForecastInputsMock = vi.fn();
vi.mock('../../../api/forecast', () => ({
  getForecastFrequencies: () => Promise.resolve([{ id: 'auto', name: 'Auto', description: 'Automatically detect' }]),
  generateForecast: vi.fn(),
  previewHorizon: vi.fn(),
  getForecastInputs: (req: unknown) => getForecastInputsMock(req),
}));
vi.mock('react-plotly.js', () => ({ __esModule: true, default: () => <div data-testid="plotly-chart" /> }));

import { ForecastTab } from '../ForecastTab';
import { useDashboardFilterStore } from '../../../store/dashboardFilterStore';
import { useResultsStore } from '../../../store/resultsStore';
import { resetScenarioSessions } from '../../../store/scenarioSessionStore';
import type { WorkflowResult } from '../../../types/modelResults';

interface Row { wflow: string; model: string; rmse: number; group?: string }

function run(rows: Row[], id = 'job-1'): WorkflowResult {
  const stats = rows.map((r) => ({
    metric: 'rmse', value: r.rmse, split: 'test', model_id: r.wflow, wflow_id: r.wflow, model: r.model, group: r.group,
  }));
  return {
    id,
    jobId: id,
    name: 'Run',
    timestamp: new Date(),
    outputs: [],
    coefficients: [],
    stats,
    modelStats: rows.map((r) => ({
      model_id: r.wflow, model: r.model, wflow_id: r.wflow, group: r.group, test_rmse: r.rmse,
      test_rmse_provenance: 'holdout',
    })),
    config: { cvFolds: 5, tuningMethod: 'grid', metrics: ['rmse'] },
    filterOptions: { workflows: [], groups: [], models: [], modelTypes: [], modelGroups: [], splits: [] },
  } as unknown as WorkflowResult;
}

function seed(result: WorkflowResult) {
  useResultsStore.setState({ results: [result], activeResultId: result.id, hydrated: true });
}

const optionTexts = (select: HTMLElement) =>
  within(select).getAllByRole('option').map((o) => o.textContent);

const FLAT: Row[] = [
  { wflow: 'formula_1_linear_reg', model: 'linear_reg', rmse: 5 },
  { wflow: 'formula_1_arima_reg', model: 'arima_reg', rmse: 2 },
];
const NESTED: Row[] = ['Algeria', 'Denmark', 'Italy'].flatMap((group) => [
  { wflow: 'formula_1_linear_reg', model: 'linear_reg', rmse: 3, group },
  { wflow: 'formula_1_decision_tree', model: 'decision_tree', rmse: 4, group },
]);

beforeEach(() => {
  cleanup();
  getForecastInputsMock.mockReset();
  getForecastInputsMock.mockResolvedValue({
    predictors: [], date_column: 'date', steps: 12, future_dates: [], last_values: {},
  });
  resetScenarioSessions();
  useDashboardFilterStore.getState().setGroupFilter([]);
});

describe('Forecast model picker', () => {
  it('names models by workflow id, marks the best and starts on it, time series or not', async () => {
    seed(run(FLAT));
    render(<ForecastTab />);
    expect(await screen.findByText('Auto')).toBeInTheDocument();
    const select = screen.getByLabelText('Model to forecast with') as HTMLSelectElement;
    expect(optionTexts(select)).toEqual([
      'formula_1_linear_reg',
      'formula_1_arima_reg (best) [time series]',
    ]);
    // The best model on the run's metric is the default here even though it is
    // a time-series model: forecasting is what those are for.
    expect(select.value).toBe('formula_1_arima_reg');
    expect(within(screen.getByTestId('forecast-pickers')).getByText('Best')).toBeInTheDocument();
    // The old picker listed bare model types under another label.
    expect(screen.queryByLabelText('Forecast model')).not.toBeInTheDocument();
    await waitFor(() =>
      expect(getForecastInputsMock).toHaveBeenLastCalledWith(
        expect.objectContaining({ workflow_id: 'job-1', model_id: 'formula_1_arima_reg' }),
      ),
    );
    // No request went out for another model on the way to the default.
    for (const [request] of getForecastInputsMock.mock.calls) {
      expect((request as { model_id?: string }).model_id).toBe('formula_1_arima_reg');
    }
  });

  it('lists each model once on a grouped run and forecasts one group, never a pooled one', async () => {
    seed(run(NESTED));
    render(<ForecastTab />);
    expect(await screen.findByText('Auto')).toBeInTheDocument();
    const model = screen.getByLabelText('Model to forecast with') as HTMLSelectElement;
    expect(optionTexts(model)).toEqual(['formula_1_linear_reg (best)', 'formula_1_decision_tree']);
    const group = screen.getByLabelText('Group to forecast') as HTMLSelectElement;
    expect(optionTexts(group)).toEqual(['Algeria', 'Denmark', 'Italy']);
    expect(group.value).toBe('Algeria');
    await waitFor(() =>
      expect(getForecastInputsMock).toHaveBeenLastCalledWith(
        expect.objectContaining({ model_id: 'formula_1_linear_reg', group: 'Algeria' }),
      ),
    );
  });

  it('keeps the model and group picked here after leaving the tab', async () => {
    seed(run(NESTED));
    const first = render(<ForecastTab />);
    expect(await screen.findByText('Auto')).toBeInTheDocument();
    fireEvent.change(screen.getByLabelText('Model to forecast with'), {
      target: { value: 'formula_1_decision_tree' },
    });
    fireEvent.change(screen.getByLabelText('Group to forecast'), { target: { value: 'Italy' } });
    first.unmount();
    render(<ForecastTab />);
    expect(await screen.findByText('Auto')).toBeInTheDocument();
    expect(screen.getByLabelText('Model to forecast with')).toHaveValue('formula_1_decision_tree');
    expect(screen.getByLabelText('Group to forecast')).toHaveValue('Italy');
  });

  it('starts again on the new run when the active run changes', async () => {
    seed(run(FLAT));
    render(<ForecastTab />);
    expect(await screen.findByText('Auto')).toBeInTheDocument();
    const other = run([{ wflow: 'recipe_1_rand_forest', model: 'rand_forest', rmse: 1 }], 'job-2');
    useResultsStore.setState({ results: [run(FLAT), other], activeResultId: 'job-2' });
    await waitFor(() =>
      expect(getForecastInputsMock).toHaveBeenLastCalledWith(
        expect.objectContaining({ workflow_id: 'job-2', model_id: 'recipe_1_rand_forest' }),
      ),
    );
  });
});
