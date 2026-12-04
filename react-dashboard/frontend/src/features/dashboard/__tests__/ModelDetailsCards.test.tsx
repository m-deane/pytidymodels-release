/**
 * Model Details: the Performance Metrics and Residual Diagnostics cards.
 *
 * The stores are real: a run with one model, its scores and its output rows is
 * placed in the results store. Only the chart components and the network
 * client are replaced.
 */

import { beforeEach, describe, expect, it, vi } from 'vitest';
import { cleanup, fireEvent, render, screen, within } from '@testing-library/react';
import '@testing-library/jest-dom';

vi.mock('../../../components/charts/SafePlot', () => ({ SafePlot: () => <div data-testid="plot" /> }));
vi.mock('react-plotly.js', () => ({ default: () => <div data-testid="plot" /> }));
vi.mock('../../../services/apiClient', () => ({
  apiClient: { getLeaderboard: vi.fn(() => Promise.resolve({ rows: [] })) },
}));
vi.mock('../../../components/diagnostics/ModelDiagnosticsPanel', () => ({
  default: () => <div data-testid="model-diagnostics" />,
}));

import { ModelDetailsTab } from '../ModelDetailsTab';
import { useModelSelectionStore } from '../../../store/modelSelectionStore';
import { useNavigationStore } from '../../../store/navigationStore';
import { useResultsStore } from '../../../store/resultsStore';
import type { ModelStats, WorkflowResult } from '../../../types/modelResults';

/** 24 train rows and 12 test rows with the given residual pattern. */
function outputs(modelId: string, trainResidual: (i: number) => number, testResidual: (i: number) => number) {
  const rows = [];
  for (let i = 0; i < 36; i++) {
    const isTrain = i < 24;
    const residuals = isTrain ? trainResidual(i) : testResidual(i - 24);
    const actuals = 100 + i;
    rows.push({
      model_id: modelId,
      wflow_id: modelId,
      model: 'boost_tree',
      date: `20${10 + Math.floor(i / 12)}-${String((i % 12) + 1).padStart(2, '0')}-01`,
      actuals,
      fitted: actuals - residuals,
      residuals,
      split: isTrain ? 'train' : 'test',
    });
  }
  return rows;
}

function seed(modelStats: Partial<ModelStats>, rows = outputs('m', () => 0.001, (i) => (i % 2 ? 40 : -45))) {
  const result = {
    id: 'job-1',
    jobId: 'job-1',
    name: 'Run',
    timestamp: new Date(),
    outputs: rows,
    coefficients: [],
    stats: [],
    modelStats: [{ model_id: 'm', model: 'boost_tree', wflow_id: 'm', ...modelStats }],
    config: { cvFolds: 5, tuningMethod: 'grid', metrics: ['rmse'] },
    filterOptions: { workflows: ['m'], groups: [], models: ['m'], modelTypes: [], modelGroups: [], splits: ['train', 'test'] },
  } as unknown as WorkflowResult;
  useResultsStore.setState({ results: [result], activeResultId: 'job-1', hydrated: true });
}

beforeEach(() => {
  cleanup();
  localStorage.removeItem('dashboard-decimal-precision');
  useNavigationStore.setState({ mainSection: 'dashboard', dashboardTab: 'details' });
  useModelSelectionStore.setState({ byRun: {}, views: {}, url: { modelKey: null, view: null } });
  window.history.replaceState(null, '', '/dashboard/details');
});

describe('Run identity', () => {
  it('does not name the run under a banner of its own: the shared run label above the tab does', async () => {
    seed({ train_rmse: 1, test_rmse: 2 });
    render(<ModelDetailsTab />);
    await screen.findByTestId('metric-change-rmse');
    expect(screen.queryByText(/Showing results from/)).not.toBeInTheDocument();
  });
});

describe('Performance Metrics card', () => {
  const overfit: Partial<ModelStats> = {
    train_rmse: 0.00164, test_rmse: 48.47,
    train_mae: 0.0011, test_mae: 36.6,
    train_smape: 0.0004, test_smape: 13.63,
    train_rsq: 1.0, test_rsq: -0.24,
  };

  it('colours a worse test score as worse, caps the change and warns of overfitting', async () => {
    seed(overfit);
    render(<ModelDetailsTab />);
    const rmse = await screen.findByTestId('metric-change-rmse');
    expect(rmse).toHaveTextContent('↑>10× train');
    expect(rmse).toHaveAttribute('data-tone', 'much_worse');
    expect(rmse.className).toContain('var(--destructive-text)');
    expect(rmse.className).not.toContain('var(--success-text)');
    const rsq = screen.getByTestId('metric-change-rsq');
    expect(rsq).toHaveTextContent('↓124%');
    expect(rsq).toHaveAttribute('data-tone', 'much_worse');
    expect(screen.getByTestId('overfit-note')).toHaveTextContent(
      /Test RMSE is more than 1,000 times train RMSE: .*likely overfit\./,
    );
  });

  it('colours a better test score as better and stays quiet about overfitting', async () => {
    seed({ train_rmse: 10, test_rmse: 8, train_mae: 8, test_mae: 6, train_smape: 5, test_smape: 4, train_rsq: 0.8, test_rsq: 0.85 });
    render(<ModelDetailsTab />);
    const rmse = await screen.findByTestId('metric-change-rmse');
    expect(rmse).toHaveTextContent('↓20%');
    expect(rmse.className).toContain('var(--success-text)');
    expect(screen.getByTestId('metric-change-rsq')).toHaveAttribute('data-tone', 'better');
    expect(screen.queryByTestId('overfit-note')).not.toBeInTheDocument();
  });

  it('U9: judged values say good, fair or weak in words and carry no fixed hex colour', async () => {
    // R² 0.85 is good, SMAPE 14 is fair; RMSE and MAE have no universal threshold.
    seed({ train_rmse: 10, test_rmse: 8, train_mae: 8, test_mae: 6, train_smape: 12, test_smape: 14, train_rsq: 0.8, test_rsq: 0.85 });
    render(<ModelDetailsTab />);
    await screen.findByText('Performance Metrics');
    const words = screen.getAllByTestId('kpi-rating');
    expect(words.map((w) => w.textContent).sort()).toEqual(['fair', 'good']);
    for (const word of words) {
      const value = word.previousElementSibling as HTMLElement;
      expect(value.getAttribute('style') ?? '').not.toMatch(/#[0-9a-f]{6}|rgb\(/i);
      expect(word.getAttribute('style') ?? '').toMatch(/var\(--(success|warning|destructive)-text\)/);
    }
  });

  it('names the default view "Test vs train", not "Overall"', async () => {
    seed(overfit);
    render(<ModelDetailsTab />);
    expect(await screen.findByRole('button', { name: 'Test vs train' })).toBeInTheDocument();
    expect(screen.queryByRole('button', { name: 'Overall' })).not.toBeInTheDocument();
  });

  it('shows SMAPE with its unit and follows the stored Decimals setting', async () => {
    localStorage.setItem('dashboard-decimal-precision', '4');
    seed({ train_rmse: 40.1, test_rmse: 50.1467, train_smape: 11.2, test_smape: 13.7745, train_mae: 30, test_mae: 37.3932, train_rsq: 0.5, test_rsq: 0.4534 });
    render(<ModelDetailsTab />);
    await screen.findByTestId('metric-change-rmse');
    expect(screen.getByText('13.7745%')).toBeInTheDocument();
    expect(screen.getByText('50.1467')).toBeInTheDocument();
    expect(screen.getByText('Train: 11.2000%')).toBeInTheDocument();
  });
});

describe('Residual Diagnostics card', () => {
  it('says which rows it used, follows Split, and names its tests for what they are', async () => {
    seed({ train_rmse: 1, test_rmse: 2 });
    render(<ModelDetailsTab />);
    const rows = await screen.findByTestId('diagnostics-rows');
    expect(rows).toHaveTextContent('Train and test rows, n=36');
    const computed = screen.getByTestId('diagnostics-computed');
    expect(within(computed).getByText('Normality (Jarque-Bera)')).toBeInTheDocument();
    expect(within(computed).queryByText(/Shapiro/)).not.toBeInTheDocument();
    expect(within(computed).getByText(/of 36 beyond 2 sd$/)).toBeInTheDocument();

    fireEvent.click(screen.getByRole('button', { name: 'Test', pressed: false }));
    expect(screen.getByTestId('diagnostics-rows')).toHaveTextContent('Test rows, n=12');
    expect(within(screen.getByTestId('diagnostics-computed')).getByText(/of 12 beyond 2 sd$/)).toBeInTheDocument();
  });

  it('shows the stored training tests as their own rows', async () => {
    seed({ n_obs_train: 24, shapiro_wilk_p: 3.67e-7, durbin_watson: 1.2451, ljung_box_pvalue: 2.63e-14, breusch_pagan_p: 3.08e-4 });
    render(<ModelDetailsTab />);
    const stored = await screen.findByTestId('diagnostics-stored');
    expect(stored).toHaveTextContent('tests on the training residuals (n=24)');
    expect(within(stored).getByText('Normality (Shapiro-Wilk)')).toBeInTheDocument();
    expect(within(stored).getByText('Autocorrelation (Ljung-Box)')).toBeInTheDocument();
    expect(within(stored).getByText('Constant variance (Breusch-Pagan)')).toBeInTheDocument();
    expect(within(stored).getByText('DW=1.25')).toBeInTheDocument();
  });

  it('shows a dash, never a default, for a test the model did not store', async () => {
    // No output rows and no stored statistics: the old card printed p=0.15 and DW=2.00.
    seed({ train_rmse: 1, test_rmse: 2 }, []);
    render(<ModelDetailsTab />);
    const stored = await screen.findByTestId('diagnostics-stored');
    expect(within(stored).getAllByText('—')).toHaveLength(4);
    expect(screen.queryByTestId('diagnostics-computed')).not.toBeInTheDocument();
    expect(screen.queryByTestId('diagnostics-rows')).not.toBeInTheDocument();
    expect(screen.queryByText(/0\.15/)).not.toBeInTheDocument();
    expect(screen.queryByText(/DW=2\.00/)).not.toBeInTheDocument();
  });
});
