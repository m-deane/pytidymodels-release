/**
 * Model Comparison sub-tabs: Comparison and Stacking (default ON). Backtest is
 * a dashboard tab of its own and is no longer a sub-tab here.
 * Stacking can be hidden with VITE_ENABLE_STACKING=0.
 */

import { describe, it, expect, vi, afterEach } from 'vitest';
import { render, screen } from '@testing-library/react';
import '@testing-library/jest-dom';

// ---------------------------------------------------------------
// Stub the lazy Backtest sub-tab with an identifiable marker.
// ---------------------------------------------------------------
vi.mock('../../backtest/BacktestTab', () => ({
  BacktestTab: () => <div data-testid="backtest-tab">BACKTEST TAB</div>,
}));
vi.mock('../../stacks/StackingPanel', () => ({
  StackingPanel: () => <div data-testid="stacking-panel-inner">STACKING PANEL</div>,
}));

// ---------------------------------------------------------------
// Stub heavy chart / sub-component modules.
// ---------------------------------------------------------------
vi.mock('../../../components/charts/SafePlot', () => ({ SafePlot: () => <div /> }));
vi.mock('../../../components/charts/MetricHeatmap', () => ({ MetricHeatmap: () => <div /> }));
vi.mock('../../../components/charts/ParallelCoordinatesChart', () => ({
  ParallelCoordinatesChart: () => <div />,
}));

// Stub the model-comparison barrel: components become no-ops, helpers return
// neutral values, and exported constants are arrays/objects as expected.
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

// Stub other dashboard sub-components used in the comparison branch.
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

// ---------------------------------------------------------------
// Stub stores / hooks.
// ---------------------------------------------------------------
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

// Import AFTER mocks.
import { ModelComparisonTab } from '../ModelComparisonTabNew';

afterEach(() => {
  vi.unstubAllEnvs();
});

describe('Model Comparison sub-tabs', () => {
  it('renders Comparison and Stacking tabs by default', () => {
    vi.stubEnv('VITE_ENABLE_STACKING', undefined as unknown as string);
    render(<ModelComparisonTab />);
    expect(screen.getByRole('button', { name: 'Comparison' })).toBeInTheDocument();
    expect(screen.getByRole('button', { name: 'Stacking' })).toBeInTheDocument();
  });

  it('no longer renders a Backtest sub-tab or the Backtest panel', () => {
    vi.stubEnv('VITE_ENABLE_STACKING', undefined as unknown as string);
    render(<ModelComparisonTab />);
    expect(screen.queryByRole('button', { name: 'Backtest' })).not.toBeInTheDocument();
    expect(screen.queryByRole('link', { name: /backtest/i })).not.toBeInTheDocument();
    expect(screen.queryByTestId('backtest-tab')).not.toBeInTheDocument();
  });

  it('hides Stacking when opted out via VITE_ENABLE_STACKING=0', () => {
    vi.stubEnv('VITE_ENABLE_STACKING', '0');
    render(<ModelComparisonTab />);
    expect(screen.queryByRole('button', { name: 'Stacking' })).not.toBeInTheDocument();
    expect(screen.queryByTestId('stacking-panel')).not.toBeInTheDocument();
  });
});
