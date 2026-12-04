/**
 * E5-stacking: Stacking sub-tab is ON by default.
 * Opt out with VITE_ENABLE_STACKING=0 / false / off / no.
 */

import { describe, it, expect, vi, afterEach } from 'vitest';
import { render, screen, fireEvent } from '@testing-library/react';
import '@testing-library/jest-dom';

vi.mock('../../backtest/BacktestTab', () => ({
  BacktestTab: () => <div data-testid="backtest-tab">BACKTEST TAB</div>,
}));
vi.mock('../../stacks/StackingPanel', () => ({
  StackingPanel: () => <div data-testid="stacking-panel-inner">STACKING PANEL</div>,
}));

vi.mock('../../../components/charts/SafePlot', () => ({ SafePlot: () => <div /> }));
vi.mock('../../../components/charts/MetricHeatmap', () => ({ MetricHeatmap: () => <div /> }));
vi.mock('../../../components/charts/ParallelCoordinatesChart', () => ({
  ParallelCoordinatesChart: () => <div />,
}));

vi.mock('../model-comparison', () => ({
  CollapsiblePanel: ({ children }: { children?: React.ReactNode }) => <div>{children}</div>,
  FilterBar: () => <div />,
  ModelSummaryTable: () => <div />,
  MetricsByAggregationSection: () => <div />,
  ModelAnalysisSection: () => <div />,
  METRICS: [],
  AGGREGATION_LEVELS: [],
  MODEL_COLORS: [],
  PLOT_AGGREGATION_OPTIONS: [],
  aggregateOutputsByPeriod: () => [],
  computeCompositeScores: (m: unknown) => m,
  selectByOneStdErr: () => null,
}));

vi.mock('../../../components/dashboard/MetricsRankingPanel', () => ({
  MetricsRankingPanel: () => <div />,
}));
vi.mock('../../../components/dashboard/QuickPresets', () => ({ QuickPresets: () => <div /> }));
vi.mock('../../../components/dashboard/CustomViewManager', () => ({ CustomViewManager: () => <div /> }));
vi.mock('../../../components/dashboard/QuickComparePanel', () => ({ QuickComparePanel: () => <div /> }));
vi.mock('../../../components/dashboard/WinnerBanner', () => ({ WinnerBanner: () => <div /> }));
vi.mock('../../../components/filters/VariableFilterPanel', () => ({ VariableFilterPanel: () => <div /> }));
vi.mock('../../../components/common/DrillDownBreadcrumb', () => ({ DrillDownBreadcrumb: () => <div /> }));
vi.mock('../../../components/common/EmptyState', () => ({ EmptyState: () => <div /> }));

const activeResult = {
  jobId: 'job-1',
  outputs: [],
  coefficients: [],
  stats: [],
  modelStats: [],
  filterOptions: { workflows: [], groups: [], models: [], modelTypes: [], modelGroups: [], splits: [] },
};

vi.mock('../../../store/themeStore', () => ({
  useThemeStore: () => ({ theme: 'light' }),
}));

vi.mock('../../../store/resultsStore', () => ({
  useResultsStore: () => ({
    getActiveResult: () => activeResult,
    getFilteredOutputs: () => [],
    getRankedModels: () => [],
    getFilteredStats: () => [],
    getCascadedFilterOptions: () => activeResult.filterOptions,
    aggregateByPeriod: () => [],
    savedFilters: {
      workflows: [], groups: [], models: [], modelTypes: [], modelGroups: [],
      splits: [], years: [], months: [],
      selectedVariables: [], excludeVariables: [], variableFilterMode: 'ANY',
      includeContains: '', excludeContains: '',
    },
    setSavedFilters: vi.fn(),
    hydrated: true,
  }),
}));

vi.mock('../../../store/navigationStore', () => ({
  useNavigationStore: Object.assign(
    () => ({ navigateToModelDetails: vi.fn() }),
    { getState: () => ({ navigateToWorkflow: vi.fn(), navigateToModelDetails: vi.fn() }) }
  ),
}));

vi.mock('../../../store/dashboardFilterStore', () => ({
  useDashboardFilterStore: (selector: (s: { setFilterFromChart: () => void }) => unknown) =>
    selector({ setFilterFromChart: vi.fn() }),
}));

vi.mock('../../../store/onboardingStore', () => ({
  useOnboardingStore: Object.assign(
    () => ({}),
    { getState: () => ({ completeMilestone: vi.fn() }) }
  ),
}));

vi.mock('../../../hooks/useGlobalFilters', () => ({
  useGlobalFilters: () => ({
    selectedModels: [],
    dateRange: { start: null, end: null },
    metricFilter: null,
    groupFilter: [],
    isActive: false,
    filterOutputs: (outputs: unknown) => outputs,
    filterStats: (stats: unknown) => stats,
    filterCoefficients: (coefs: unknown) => coefs,
  }),
}));

vi.mock('../../../hooks/useDrillDown', () => ({
  useDrillDown: () => ({
    stack: [],
    drillTo: vi.fn(),
    resetDrillDown: vi.fn(),
    drillDown: vi.fn(),
  }),
}));

import { ModelComparisonTab } from '../ModelComparisonTabNew';

afterEach(() => {
  vi.unstubAllEnvs();
});

describe('E5-stacking: Stacking sub-tab default ON', () => {
  it('offers and mounts Stacking by default when the flag is unset', async () => {
    vi.stubEnv('VITE_ENABLE_STACKING', undefined as unknown as string);
    render(<ModelComparisonTab />);

    const stackingBtn = screen.getByRole('button', { name: 'Stacking' });
    expect(stackingBtn).toBeInTheDocument();

    fireEvent.click(stackingBtn);
    expect(await screen.findByTestId('stacking-panel')).toBeInTheDocument();
    expect(await screen.findByTestId('stacking-panel-inner')).toBeInTheDocument();
  });

  it('still mounts Stacking when VITE_ENABLE_STACKING=1', async () => {
    vi.stubEnv('VITE_ENABLE_STACKING', '1');
    render(<ModelComparisonTab />);
    expect(screen.getByRole('button', { name: 'Stacking' })).toBeInTheDocument();
  });

  it('hides Stacking when VITE_ENABLE_STACKING=0', () => {
    vi.stubEnv('VITE_ENABLE_STACKING', '0');
    render(<ModelComparisonTab />);

    expect(screen.queryByRole('button', { name: 'Stacking' })).not.toBeInTheDocument();
    expect(screen.queryByTestId('stacking-panel')).not.toBeInTheDocument();
  });
});
