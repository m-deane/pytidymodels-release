/**
 * Explain tab: the empty state with no run, the model picker and the three
 * views (SHAP, Relationships, Story) that moved here from Model Details, and
 * that Model Details no longer offers them.
 *
 * The stores are real. Only the network-backed chart components are replaced
 * by markers that show the props they were given.
 */

import { describe, it, expect, beforeEach, vi } from 'vitest';
import { act, cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react';
import '@testing-library/jest-dom';

vi.mock('../../../components/charts/SafePlot', () => ({ SafePlot: () => <div data-testid="plot" /> }));
vi.mock('react-plotly.js', () => ({ default: () => <div data-testid="plot" /> }));

interface ShapProps {
  workflowId: string;
  modelId?: string;
  group?: string;
}
vi.mock('../../../components/interpret', () => ({
  ShapSummaryPlot: (p: ShapProps) => (
    <div data-testid="shap-summary">{`${p.workflowId}|${p.modelId}|${p.group ?? ''}`}</div>
  ),
  ShapWaterfallPlot: () => <div data-testid="shap-waterfall" />,
  ShapDependencePlot: (p: ShapProps & { feature: string }) => (
    <div data-testid="shap-dependence">{p.feature}</div>
  ),
  ShapTemporalPlot: () => <div data-testid="shap-temporal" />,
  ShapPooledBadge: () => null,
  pooledShapNote: () => '',
}));

const getShapObservations = vi.fn();
const getShapInteractions = vi.fn();
const getShapStatus = vi.fn();
const computeShap = vi.fn();
vi.mock('../../../api/interpret', () => ({
  getShapObservations: (...a: unknown[]) => getShapObservations(...a),
  getShapInteractions: (...a: unknown[]) => getShapInteractions(...a),
  getShapStatus: (...a: unknown[]) => getShapStatus(...a),
  computeShap: (...a: unknown[]) => computeShap(...a),
}));

const getPDPData = vi.fn();
vi.mock('../../../services/apiClient', () => ({
  apiClient: {
    getPDPData: (...a: unknown[]) => getPDPData(...a),
    getLeaderboard: vi.fn(() => Promise.resolve({ rows: [] })),
  },
}));

vi.mock('../../story/StoryTab', () => ({
  default: (p: { modelId?: string; group?: string }) => (
    <div data-testid="story-panel">{`STORY PANEL ${p.modelId ?? ''}|${p.group ?? ''}`}</div>
  ),
}));
vi.mock('../../../components/diagnostics/ModelDiagnosticsPanel', () => ({
  default: () => <div data-testid="model-diagnostics" />,
}));

import { ExplainTab } from '../ExplainTab';
import { ModelDetailsTab } from '../../dashboard/ModelDetailsTab';
import { useToastStore } from '../../../components/ui/toastStore';
import { useModelSelectionStore } from '../../../store/modelSelectionStore';
import { useNavigationStore } from '../../../store/navigationStore';
import { useResultsStore } from '../../../store/resultsStore';
import type { WorkflowResult } from '../../../types/modelResults';

function run(overrides: Partial<WorkflowResult> = {}): WorkflowResult {
  return {
    id: 'job-1',
    jobId: 'job-1',
    name: 'Run',
    timestamp: new Date(),
    outputs: [
      { model_id: 'lin', wflow_id: 'w_lin', model: 'linear_reg', date: '2024-01-01', actuals: 1, fitted: 1.1, residuals: -0.1, split: 'train' },
      { model_id: 'lin', wflow_id: 'w_lin', model: 'linear_reg', date: '2024-02-01', actuals: 2, fitted: 1.9, residuals: 0.1, split: 'test' },
    ],
    coefficients: [
      { model_id: 'lin', wflow_id: 'w_lin', model: 'linear_reg', variable: 'Intercept', coefficient: 1 },
      { model_id: 'lin', wflow_id: 'w_lin', model: 'linear_reg', variable: 'price', coefficient: 2 },
      { model_id: 'tree', wflow_id: 'w_tree', model: 'rand_forest', variable: 'promo', coefficient: 0.7 },
    ],
    stats: [],
    modelStats: [
      { model_id: 'lin', model: 'linear_reg', wflow_id: 'w_lin', test_rmse: 0.5, test_rsq: 0.9 },
      { model_id: 'tree', model: 'rand_forest', wflow_id: 'w_tree', test_rmse: 0.6, test_rsq: 0.8 },
    ],
    config: { cvFolds: 5, tuningMethod: 'grid', metrics: ['rmse'] },
    filterOptions: { workflows: ['w_lin', 'w_tree'], groups: [], models: ['lin', 'tree'], modelTypes: [], modelGroups: [], splits: ['train', 'test'] },
    ...overrides,
  } as unknown as WorkflowResult;
}

function seed(result: WorkflowResult | null) {
  useResultsStore.setState({
    results: result ? [result] : [],
    activeResultId: result ? result.id : null,
    hydrated: true,
  });
}

beforeEach(() => {
  cleanup();
  vi.clearAllMocks();
  getShapObservations.mockResolvedValue({ observations: [{ observation_id: 4, date: '2024-02-01' }] });
  getShapInteractions.mockResolvedValue({ feature_pairs: [], values: [] });
  getShapStatus.mockResolvedValue({ state: 'ready', message: '' });
  useNavigationStore.setState({ mainSection: 'dashboard', dashboardTab: 'explain' });
  useModelSelectionStore.setState({ byRun: {}, views: {}, url: { modelKey: null, view: null } });
  useToastStore.setState({ toasts: [] });
  window.history.replaceState(null, '', '/dashboard/explain');
});

/** A run with a linear model and an ARIMA model that share their predictors. */
function arimaRun(): WorkflowResult {
  const arima = { model_id: 'arima', wflow_id: 'w_arima', model: 'arima_reg' };
  return run({
    coefficients: [
      { model_id: 'lin', wflow_id: 'w_lin', model: 'linear_reg', variable: 'Intercept', coefficient: 1 },
      { model_id: 'lin', wflow_id: 'w_lin', model: 'linear_reg', variable: 'brent', coefficient: 2 },
      { ...arima, variable: 'intercept', coefficient: 480 },
      { ...arima, variable: 'brent', coefficient: -0.2 },
      { ...arima, variable: 'dubai', coefficient: 0.9 },
      { ...arima, variable: 'ar.L1', coefficient: 0.7 },
      { ...arima, variable: 'sigma2', coefficient: 9000 },
    ],
    modelStats: [
      { model_id: 'lin', model: 'linear_reg', wflow_id: 'w_lin', test_rmse: 0.5 },
      { model_id: 'arima', model: 'arima_reg', wflow_id: 'w_arima', test_rmse: 0.6 },
    ],
  } as unknown as Partial<WorkflowResult>);
}

describe('Explain tab with no run', () => {
  it('says what to do and offers the way to the builder', () => {
    seed(null);
    render(<ExplainTab />);
    expect(screen.getByRole('heading', { name: 'No run loaded' })).toBeInTheDocument();
    expect(screen.getByText(/SHAP values, PDP \/ ICE \/ ALE curves/)).toBeInTheDocument();
    expect(screen.queryByLabelText('Selected Model')).not.toBeInTheDocument();
    fireEvent.click(screen.getByRole('button', { name: 'Go to Build & Execute' }));
    expect(useNavigationStore.getState().mainSection).toBe('workflow');
    expect(useNavigationStore.getState().workflowTab).toBe('build');
  });
});

describe('Explain tab on a multi-model run', () => {
  it('opens on SHAP for the first model and follows the model picker', async () => {
    seed(run());
    render(<ExplainTab />);
    const views = screen.getByRole('group', { name: 'Explanation views' });
    expect(within(views).getAllByRole('button').map((b) => b.textContent)).toEqual([
      'SHAP',
      'Relationships',
      'Story',
    ]);
    expect(within(views).getByRole('button', { name: 'SHAP' })).toHaveAttribute('aria-current', 'true');

    const picker = screen.getByLabelText('Selected Model') as HTMLSelectElement;
    expect([...picker.options].map((o) => o.value)).toEqual(['lin', 'tree']);
    expect(await screen.findByTestId('shap-summary')).toHaveTextContent('job-1|lin|');
    expect(screen.getByTestId('shap-dependence')).toHaveTextContent('price');
    await waitFor(() =>
      expect(getShapObservations).toHaveBeenCalledWith({ workflow_id: 'job-1', model_id: 'lin', group: undefined }),
    );
    // The explained row arrives, so the waterfall is drawn for it.
    expect(await screen.findByTestId('shap-waterfall')).toBeInTheDocument();

    fireEvent.change(picker, { target: { value: 'tree' } });
    expect(await screen.findByTestId('shap-summary')).toHaveTextContent('job-1|tree|');
    expect(screen.getByTestId('shap-dependence')).toHaveTextContent('promo');
  });

  it('generates a relationship curve for the selected model and keeps it across views', async () => {
    getPDPData.mockResolvedValue({ model: 'lin', variable: 'price', x_values: [1, 2], y_values: [3, 4] });
    seed(run());
    render(<ExplainTab />);
    fireEvent.click(screen.getByRole('button', { name: 'Relationships' }));
    expect(screen.queryByTestId('shap-summary')).not.toBeInTheDocument();
    expect(screen.getByText('Select a feature and plot type, then click Generate.')).toBeInTheDocument();
    await act(async () => {
      fireEvent.click(screen.getByRole('button', { name: 'Generate' }));
    });
    expect(getPDPData).toHaveBeenCalledWith('job-1', 'lin', 'price', false, 'PDP', undefined);
    await waitFor(() =>
      expect(screen.queryByText('Select a feature and plot type, then click Generate.')).not.toBeInTheDocument(),
    );

    fireEvent.click(screen.getByRole('button', { name: 'Story' }));
    expect(await screen.findByTestId('story-panel')).toBeInTheDocument();
    // A Story is written for one model: the picker stays beside it.
    expect(screen.getByLabelText('Selected Model')).toBeInTheDocument();

    fireEvent.click(screen.getByRole('button', { name: 'Relationships' }));
    expect(screen.queryByText('Select a feature and plot type, then click Generate.')).not.toBeInTheDocument();
    expect(getPDPData).toHaveBeenCalledTimes(1);
  });

  it('offers each group of a grouped run and passes the group on', async () => {
    seed(
      run({
        modelStats: [
          { model_id: 'lin', model: 'linear_reg', wflow_id: 'w_lin', group: 'Denmark', test_rmse: 0.5 },
          { model_id: 'lin', model: 'linear_reg', wflow_id: 'w_lin', group: 'Italy', test_rmse: 0.6 },
        ],
        coefficients: [
          { model_id: 'lin', wflow_id: 'w_lin', model: 'linear_reg', group: 'Italy', variable: 'brent', coefficient: 2 },
        ],
      } as unknown as Partial<WorkflowResult>),
    );
    render(<ExplainTab />);
    const picker = screen.getByLabelText('Selected Model') as HTMLSelectElement;
    expect([...picker.options].map((o) => o.value)).toEqual(['lin::Denmark', 'lin::Italy']);
    fireEvent.change(picker, { target: { value: 'lin::Italy' } });
    expect(await screen.findByTestId('shap-summary')).toHaveTextContent('job-1|lin|Italy');
    expect(getShapStatus).toHaveBeenLastCalledWith({
      workflow_id: 'job-1',
      model_id: 'lin',
      group: 'Italy',
    });
  });

  it('says SHAP cannot run for an imported result instead of calling the backend', () => {
    seed(run({ jobId: undefined, isImported: true }));
    render(<ExplainTab />);
    expect(screen.getByText('SHAP analysis is unavailable for imported results')).toBeInTheDocument();
    expect(getShapObservations).not.toHaveBeenCalled();
    expect(getShapStatus).not.toHaveBeenCalled();
  });
});

describe('SHAP view for a model with no SHAP values', () => {
  it('shows one empty state with the compute action and none of the SHAP controls', async () => {
    getShapStatus.mockResolvedValueOnce({
      state: 'computable',
      message: 'SHAP values were not computed when this run was made.',
    });
    computeShap.mockResolvedValue({ model_id: 'lin', n_rows: 200, n_observations: 100 });
    seed(run());
    render(<ExplainTab />);

    const empty = await screen.findByTestId('shap-empty-state');
    expect(empty).toHaveTextContent('No SHAP values for this model yet');
    // One message: no plot, no sub-view tabs, no Observation or Feature control.
    expect(screen.queryByTestId('shap-summary')).not.toBeInTheDocument();
    expect(screen.queryByRole('button', { name: 'Temporal' })).not.toBeInTheDocument();
    expect(screen.queryByText('Observation (by date)')).not.toBeInTheDocument();
    expect(screen.queryByText('Feature for Dependence Plot')).not.toBeInTheDocument();
    expect(getShapObservations).not.toHaveBeenCalled();

    // Computing saves the values with the run; the view then loads them.
    fireEvent.click(screen.getByRole('button', { name: 'Compute SHAP for this model' }));
    expect(await screen.findByTestId('shap-summary')).toHaveTextContent('job-1|lin|');
    expect(computeShap).toHaveBeenCalledWith({ workflow_id: 'job-1', model_id: 'lin', group: undefined });
    expect(screen.queryByTestId('shap-empty-state')).not.toBeInTheDocument();
    expect(screen.getByText('Observation (by date)')).toBeInTheDocument();
  });

  it('says in plain words that the server has no SHAP and points to the other views', async () => {
    getShapStatus.mockResolvedValue({
      state: 'unavailable',
      message: 'SHAP is not available on this server. Use Relationships or the Importance view instead.',
      admin_detail: 'For the server\'s administrator: install the shap package with pip install shap==0.48.0.',
    });
    seed(run());
    render(<ExplainTab />);

    const empty = await screen.findByTestId('shap-empty-state');
    expect(within(empty).getByText('SHAP is not available on this server')).toBeInTheDocument();
    expect(within(empty).getByText('Use Relationships or the Importance view instead.')).toBeInTheDocument();
    expect(screen.queryByRole('button', { name: 'Compute SHAP for this model' })).not.toBeInTheDocument();
    expect(screen.getByTestId('shap-admin-detail')).toHaveTextContent('pip install shap==0.48.0');

    fireEvent.click(within(empty).getByRole('button', { name: 'Open Relationships' }));
    expect(
      within(screen.getByRole('group', { name: 'Explanation views' })).getByRole('button', {
        name: 'Relationships',
      }),
    ).toHaveAttribute('aria-current', 'true');
  });

  it('opens the Importance view of the same model in Model Details', async () => {
    getShapStatus.mockResolvedValue({
      state: 'unsupported',
      message: 'SHAP cannot explain a arima_reg model: it forecasts from the series itself.',
    });
    seed(run());
    render(<ExplainTab />);
    const empty = await screen.findByTestId('shap-empty-state');
    expect(empty).toHaveTextContent('SHAP cannot explain this model');
    fireEvent.click(within(empty).getByRole('button', { name: 'Open the Importance view' }));
    expect(useNavigationStore.getState().dashboardTab).toBe('details');
    expect(useModelSelectionStore.getState().views.details).toBe('model_diagnostics');
  });

  it('shows the refusal of a failed computation once, in the server\'s plain sentence', async () => {
    getShapStatus.mockResolvedValue({ state: 'computable', message: '' });
    computeShap.mockRejectedValue(
      Object.assign(new Error('SHAP values could not be computed for this model.'), { status: 422 }),
    );
    seed(run());
    render(<ExplainTab />);
    fireEvent.click(await screen.findByRole('button', { name: 'Compute SHAP for this model' }));
    const alert = await screen.findByTestId('shap-compute-error');
    expect(alert).toHaveTextContent('SHAP values could not be computed for this model.');
    expect(screen.getAllByRole('alert')).toHaveLength(1);
    expect(useToastStore.getState().toasts).toEqual([]);
    // The action is offered again.
    expect(screen.getByRole('button', { name: 'Compute SHAP for this model' })).toBeInTheDocument();
  });
});

describe('Story view', () => {
  it('is written for the model and group in Selected Model', async () => {
    seed(run());
    render(<ExplainTab />);
    fireEvent.click(screen.getByRole('button', { name: 'Story' }));
    expect(await screen.findByTestId('story-panel')).toHaveTextContent('STORY PANEL lin|');
    const picker = screen.getByLabelText('Selected Model') as HTMLSelectElement;
    fireEvent.change(picker, { target: { value: 'tree' } });
    expect(screen.getByTestId('story-panel')).toHaveTextContent('STORY PANEL tree|');
  });
});

describe('Relationships on a time-series model', () => {
  function openArimaRelationships() {
    seed(arimaRun());
    render(<ExplainTab />);
    fireEvent.change(screen.getByLabelText('Selected Model'), { target: { value: 'arima' } });
    fireEvent.click(screen.getByRole('button', { name: 'Relationships' }));
  }

  it('offers the input columns and none of the model parameters', async () => {
    getPDPData.mockResolvedValue({ model: 'arima', variable: 'brent', x_values: [1, 2], y_values: [3, 4] });
    openArimaRelationships();
    const feature = screen
      .getAllByRole('combobox')
      .find((el) => [...(el as HTMLSelectElement).options].some((o) => o.value === 'brent')) as HTMLSelectElement;
    expect([...feature.options].map((o) => o.value)).toEqual(['brent', 'dubai']);
    expect(feature.value).toBe('brent');
    await act(async () => {
      fireEvent.click(screen.getByRole('button', { name: 'Generate' }));
    });
    expect(getPDPData).toHaveBeenCalledWith('job-1', 'arima', 'brent', false, 'PDP', undefined);
  });

  it('reports a failed curve once, inline, in plain words and with no toast', async () => {
    getPDPData.mockRejectedValue(
      new Error(
        "Cannot compute partial dependence for variable 'brent' on model 'arima'. Available output variables: ['actuals', 'cooks_d']. Available coefficient terms: ['ar.L1', 'sigma2'].",
      ),
    );
    openArimaRelationships();
    await act(async () => {
      fireEvent.click(screen.getByRole('button', { name: 'Generate' }));
    });
    const alerts = await screen.findAllByTestId('relationship-error');
    expect(alerts).toHaveLength(1);
    expect(alerts[0]).toHaveTextContent(/^No PDP curve could be computed for brent\./);
    expect(alerts[0]).not.toHaveTextContent(/Available|cooks_d/);
    expect(useToastStore.getState().toasts).toEqual([]);
  });
});

describe('Selection shared with Model Details', () => {
  it('opens Explain on the model chosen on Model Details, and back', async () => {
    seed(run());
    // Each tab writes its selection only to its own address.
    window.history.replaceState(null, '', '/dashboard/details');
    const details = render(<ModelDetailsTab />);
    const detailsPicker = (await screen.findByLabelText('Selected Model')) as HTMLSelectElement;
    expect(detailsPicker.value).toBe('lin');
    fireEvent.change(detailsPicker, { target: { value: 'tree' } });
    fireEvent.click(screen.getByRole('button', { name: 'Coefficients Table' }));
    expect(window.location.search).toBe('?model=tree&view=coefficients_table');
    details.unmount();
    // Leaving the tab takes its parameters out of the address bar.
    expect(window.location.search).toBe('');

    window.history.replaceState(null, '', '/dashboard/explain');
    const explain = render(<ExplainTab />);
    expect((screen.getByLabelText('Selected Model') as HTMLSelectElement).value).toBe('tree');
    expect(await screen.findByTestId('shap-summary')).toHaveTextContent('job-1|tree|');
    fireEvent.click(screen.getByRole('button', { name: 'Relationships' }));
    expect(window.location.search).toBe('?model=tree&view=relationships');
    fireEvent.change(screen.getByLabelText('Selected Model'), { target: { value: 'lin' } });
    explain.unmount();

    window.history.replaceState(null, '', '/dashboard/details');
    render(<ModelDetailsTab />);
    expect(((await screen.findByLabelText('Selected Model')) as HTMLSelectElement).value).toBe('lin');
    // Model Details reopens on the view it was left on.
    expect(screen.getByRole('button', { name: 'Coefficients Table' })).toHaveAttribute(
      'aria-current',
      'true',
    );
  });

  it('opens on the model and view named in the link', () => {
    useModelSelectionStore.setState({ url: { modelKey: 'tree', view: 'relationships' } });
    seed(run());
    render(<ExplainTab />);
    expect((screen.getByLabelText('Selected Model') as HTMLSelectElement).value).toBe('tree');
    expect(screen.getByRole('button', { name: 'Relationships' })).toHaveAttribute('aria-current', 'true');
  });

  it('falls back to the first model when the link names one the run does not have', () => {
    useModelSelectionStore.setState({ url: { modelKey: 'gone', view: null } });
    seed(run());
    render(<ExplainTab />);
    expect((screen.getByLabelText('Selected Model') as HTMLSelectElement).value).toBe('lin');
  });
});

describe('Model Details after the explanation views moved out', () => {
  it('has no SHAP, Relationships or Story view', async () => {
    seed(run());
    render(<ModelDetailsTab />);
    expect(await screen.findByRole('group', { name: 'Attribution views' })).toBeInTheDocument();
    const attribution = screen.getByRole('group', { name: 'Attribution views' });
    expect(within(attribution).getAllByRole('button').map((b) => b.textContent)).toEqual([
      'Coefficients',
      'Coefficients Table',
    ]);
    for (const name of ['SHAP', 'Relationships', 'Story']) {
      expect(screen.queryByRole('button', { name })).not.toBeInTheDocument();
      expect(screen.queryByRole('link', { name })).not.toBeInTheDocument();
    }
    expect(screen.queryByTestId('shap-summary')).not.toBeInTheDocument();
    expect(screen.queryByTestId('story-panel')).not.toBeInTheDocument();
  });
});
