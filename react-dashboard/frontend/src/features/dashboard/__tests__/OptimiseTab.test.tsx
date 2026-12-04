/**
 * Optimise tab: the empty state with no run, its own model and group pickers
 * over the fitted run, the panel it hosts, and that What-If no longer renders
 * Optimise. The stores are real; only the network module is replaced.
 */

import { describe, it, expect, beforeEach, vi } from 'vitest';
import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react';
import '@testing-library/jest-dom';

vi.mock('../../../components/charts/SafePlot', () => ({ SafePlot: () => <div data-testid="plot" /> }));
vi.mock('react-plotly.js', () => ({ default: () => <div data-testid="plot" /> }));

vi.mock('../../../api/whatif', async (importOriginal) => {
  const actual = await importOriginal<typeof import('../../../api/whatif')>();
  return {
    ...actual,
    getFeatureMetadata: vi.fn(),
    whatIfPredict: vi.fn(),
    whatIfSensitivity: vi.fn(),
    optimizeInputs: vi.fn(),
  };
});

import { OptimiseTab } from '../OptimiseTab';
import { WhatIfPanel } from '../../../components/dashboard/whatif/WhatIfPanel';
import { getFeatureMetadata, optimizeInputs, whatIfPredict } from '../../../api/whatif';
import { useDashboardFilterStore } from '../../../store/dashboardFilterStore';
import { useNavigationStore } from '../../../store/navigationStore';
import { useResultsStore } from '../../../store/resultsStore';
import { resetScenarioSessions } from '../../../store/scenarioSessionStore';
import type { WorkflowResult } from '../../../types/modelResults';

function stat(wflow: string, model: string, group?: string) {
  return { metric: 'rmse', value: 1, split: 'test', model_id: wflow, wflow_id: wflow, model, group };
}

function run(stats: ReturnType<typeof stat>[], overrides: Partial<WorkflowResult> = {}): WorkflowResult {
  return {
    id: 'job-1',
    jobId: 'job-1',
    name: 'Run',
    timestamp: new Date(),
    outputs: [],
    coefficients: [],
    stats,
    modelStats: stats.map((s) => ({ model_id: s.model_id, model: s.model, wflow_id: s.wflow_id, group: s.group })),
    config: { cvFolds: 5, tuningMethod: 'grid', metrics: ['rmse'] },
    filterOptions: { workflows: [], groups: [], models: [], modelTypes: [], modelGroups: [], splits: [] },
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

const METADATA = {
  features: [
    { name: 'x', type: 'numeric', min: 0, max: 5, mean: 1, percentiles: { p50: 2 }, available: true },
    { name: 'day', type: 'datetime' },
  ],
  outcome: 'y',
  model_id: 'wf_linear',
};

beforeEach(() => {
  cleanup();
  vi.clearAllMocks();
  resetScenarioSessions();
  useDashboardFilterStore.getState().setGroupFilter([]);
  useNavigationStore.setState({ mainSection: 'dashboard', dashboardTab: 'optimise' });
  vi.mocked(getFeatureMetadata).mockResolvedValue(METADATA as never);
  vi.mocked(whatIfPredict).mockResolvedValue({
    prediction: 2,
    prediction_lower: null,
    prediction_upper: null,
    baseline_prediction: 2,
    delta: 0,
    features_used: { x: 2 },
    model_id: 'wf_linear',
  } as never);
});

describe('Optimise tab with no run', () => {
  it('says to run a workflow first and links to the builder', () => {
    seed(null);
    render(<OptimiseTab />);
    expect(screen.getByRole('heading', { name: 'No run loaded' })).toBeInTheDocument();
    expect(screen.getByText(/This tab offers optimisation on a fitted model/)).toBeInTheDocument();
    expect(screen.queryByTestId('optimise-panel')).not.toBeInTheDocument();
    expect(getFeatureMetadata).not.toHaveBeenCalled();
    fireEvent.click(screen.getByRole('button', { name: 'Go to Build & Execute' }));
    expect(useNavigationStore.getState().workflowTab).toBe('build');
  });

  it('says an imported result has no live model to search', () => {
    seed(run([stat('wf_linear', 'linear_reg')], { jobId: undefined, isImported: true }));
    render(<OptimiseTab />);
    expect(screen.getByRole('heading', { name: 'Optimise needs a live run' })).toBeInTheDocument();
    expect(screen.getByText(/This result was imported from a file/)).toBeInTheDocument();
    expect(screen.getByRole('button', { name: 'Open a past run in Experiments' })).toBeInTheDocument();
  });
});

describe('Optimise tab on a fitted run', () => {
  it('shows the panel for a single-model run without scoring a What-If prediction', async () => {
    seed(run([stat('wf_linear', 'linear_reg')]));
    render(<OptimiseTab />);
    expect(await screen.findByTestId('optimise-panel')).toBeInTheDocument();
    expect(getFeatureMetadata).toHaveBeenCalledWith('job-1', 'wf_linear', undefined);
    // One model: it is named, not offered in a picker.
    expect(screen.queryByLabelText('Select model to optimise')).not.toBeInTheDocument();
    expect(screen.getByText('wf_linear')).toBeInTheDocument();
    // The datetime column is not a decision variable; x carries its training range.
    expect(screen.getByLabelText('x low')).toHaveValue('0');
    expect(screen.getByLabelText('x high')).toHaveValue('5');
    expect(screen.queryByLabelText('day low')).not.toBeInTheDocument();
    expect(whatIfPredict).not.toHaveBeenCalled();
  });

  it('searches from the baseline of the model chosen in its own picker', async () => {
    vi.mocked(optimizeInputs).mockResolvedValue({
      best_inputs: { x: 5 },
      predicted: 10,
      baseline_predicted: 2,
      improvement: 8,
      history: [],
      n_evals: 2,
      converged: true,
      method: 'linprog',
      warnings: [],
      sign_check: [],
      model_id: 'wf_tree',
    } as never);
    seed(run([stat('wf_linear', 'linear_reg'), stat('wf_tree', 'rand_forest')]));
    render(<OptimiseTab />);
    const picker = (await screen.findByLabelText('Select model to optimise')) as HTMLSelectElement;
    expect([...picker.options].map((o) => o.value)).toEqual(['wf_linear', 'wf_tree']);
    fireEvent.change(picker, { target: { value: 'wf_tree' } });
    await waitFor(() => expect(getFeatureMetadata).toHaveBeenCalledWith('job-1', 'wf_tree', undefined));
    // No input is ticked to start with: the user says which ones can change.
    fireEvent.click(await screen.findByLabelText('Include x'));
    fireEvent.click(screen.getByTestId('optimise-run'));
    await waitFor(() => expect(optimizeInputs).toHaveBeenCalledTimes(1));
    expect(vi.mocked(optimizeInputs).mock.calls[0][0]).toMatchObject({
      workflow_id: 'job-1',
      model_id: 'wf_tree',
      group_val: null,
      baseline: { x: 2 },
      decision_vars: { x: { low: 0, high: 5 } },
    });
    expect(await screen.findByTestId('optimise-best-x')).toHaveTextContent('5.000');
    expect(whatIfPredict).not.toHaveBeenCalled();
  });

  it('offers the groups of a grouped run and sends the chosen one', async () => {
    seed(run([stat('wf_linear', 'linear_reg', 'Denmark'), stat('wf_linear', 'linear_reg', 'Italy')]));
    render(<OptimiseTab />);
    const group = (await screen.findByLabelText('Select group context for optimisation')) as HTMLSelectElement;
    expect([...group.options].map((o) => o.value)).toEqual(['', 'Denmark', 'Italy']);
    fireEvent.change(group, { target: { value: 'Italy' } });
    await waitFor(() => expect(getFeatureMetadata).toHaveBeenCalledWith('job-1', 'wf_linear', 'Italy'));
  });

  it('refuses a run of time-series models only', async () => {
    seed(run([stat('wf_arima', 'arima_reg')]));
    render(<OptimiseTab />);
    expect(await screen.findByText('Optimise Not Available for Time Series Models')).toBeInTheDocument();
    expect(screen.queryByTestId('optimise-panel')).not.toBeInTheDocument();
  });
});

describe('What-If after Optimise moved out', () => {
  it('renders its own controls and no Optimise panel, header or link', async () => {
    seed(run([stat('wf_linear', 'linear_reg'), stat('wf_tree', 'rand_forest')]));
    render(<WhatIfPanel />);
    expect(await screen.findByText('What-If Analysis')).toBeInTheDocument();
    expect(screen.getByLabelText('Select model for What-If scoring')).toBeInTheDocument();
    expect(screen.getByRole('button', { name: /Sensitivity/ })).toBeInTheDocument();
    await waitFor(() => expect(whatIfPredict).toHaveBeenCalled());
    expect(screen.queryByTestId('optimise-panel')).not.toBeInTheDocument();
    expect(screen.queryByTestId('optimise-run')).not.toBeInTheDocument();
    expect(screen.queryByRole('button', { name: /optimi[sz]e/i })).not.toBeInTheDocument();
    expect(screen.queryByRole('link', { name: /optimi[sz]e/i })).not.toBeInTheDocument();
    expect(screen.queryByText('Optimise')).not.toBeInTheDocument();
  });
});
