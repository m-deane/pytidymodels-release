/**
 * H6 regression (ultra review 2026-06-10, 04 U2): the CV row requirement is
 * validated INLINE in the split panel, at config time — previously
 * "Not enough data to create any splits. Need at least 450 rows, have 200
 * rows" only surfaced as a clipped toast after the run had already failed.
 */

import { describe, it, expect, vi, beforeEach } from 'vitest';
import { render, screen } from '@testing-library/react';
import '@testing-library/jest-dom';

// ---------------------------------------------------------------
// Mock framer-motion (panel uses AnimatePresence + motion.div)
// ---------------------------------------------------------------

vi.mock('framer-motion', () => ({
  motion: {
    div: ({ children, ...props }: React.HTMLAttributes<HTMLDivElement> & { children?: React.ReactNode }) => (
      <div {...props}>{children}</div>
    ),
  },
  AnimatePresence: ({ children }: { children: React.ReactNode }) => <>{children}</>,
}));

// ---------------------------------------------------------------
// Mock workflow store
// ---------------------------------------------------------------

function dailyRows(n: number): Array<Record<string, unknown>> {
  const t0 = new Date('2024-01-01').getTime();
  return Array.from({ length: n }, (_, i) => ({
    date: new Date(t0 + i * 86_400_000).toISOString().slice(0, 10),
    y: i,
  }));
}

const baseTsConfig = {
  trainTestSplit: 0.8,
  splitType: 'time' as const,
  useExplicitDates: false,
  trainStartDate: undefined as string | undefined,
  trainEndDate: undefined as string | undefined,
  testStartDate: undefined as string | undefined,
  testEndDate: undefined as string | undefined,
  cvEnabled: true,
  initial: 12,
  assess: 3,
  skip: 1,
  slices: 5,
  cumulative: true,
  windowUnit: 'months' as const,
  cvDetailCollapsed: true,
};

const mockState = {
  timeSeriesSplitConfig: { ...baseTsConfig },
  setTimeSeriesSplitConfig: vi.fn(),
  dataConfig: { dateColumn: 'date', groupColumn: null },
  getSelectedFile: vi.fn(() => ({ rows: 200, parsedData: { data: dailyRows(200) } })),
  setWorkflowSetConfig: vi.fn(),
  setCVConfig: vi.fn(),
  cvConfig: { method: 'time_series_cv', params: {} },
};

vi.mock('../../store/workflowStore', () => ({
  useWorkflowStore: () => mockState,
}));

import { TrainTestSplitPanel } from '../workflow/TrainTestSplitPanel';

describe('TrainTestSplitPanel — CV pre-flight inline message (H6)', () => {
  beforeEach(() => {
    vi.clearAllMocks();
    mockState.timeSeriesSplitConfig = { ...baseTsConfig };
    mockState.getSelectedFile.mockImplementation(() => ({
      rows: 200,
      parsedData: { data: dailyRows(200) },
    }));
  });

  it('shows an inline error when the dataset cannot produce any CV fold', () => {
    render(<TrainTestSplitPanel />);
    const alert = screen.getByTestId('cv-preflight-message');
    expect(alert).toHaveAttribute('role', 'alert');
    // U2 reference numbers: 12 months (360 rows) + 3 months (90 rows) = 450 vs 200.
    expect(alert.textContent).toMatch(/at least 450 rows/);
    expect(alert.textContent).toMatch(/200 rows/);
  });

  it('shows no row-requirement alert when the dataset is large enough', () => {
    mockState.getSelectedFile.mockImplementation(() => ({
      rows: 1200,
      parsedData: { data: dailyRows(1200) },
    }));
    render(<TrainTestSplitPanel />);
    const alert = screen.queryByTestId('cv-preflight-message');
    // Either no message at all, or only the softer "fewer folds" notice —
    // never the blocking "cannot create any folds" error.
    if (alert) {
      expect(alert.textContent).not.toMatch(/cannot create any folds/);
    }
  });

  it('shows nothing when CV is disabled', () => {
    mockState.timeSeriesSplitConfig = { ...baseTsConfig, cvEnabled: false };
    render(<TrainTestSplitPanel />);
    expect(screen.queryByTestId('cv-preflight-message')).toBeNull();
  });
});

// ---------------------------------------------------------------
// Section C — walk-forward needs a parseable date column
// ---------------------------------------------------------------

describe('TrainTestSplitPanel — walk-forward needs a date column (Section C)', () => {
  beforeEach(() => {
    vi.clearAllMocks();
    mockState.timeSeriesSplitConfig = { ...baseTsConfig };
    mockState.dataConfig = { dateColumn: 'date', groupColumn: null };
    mockState.getSelectedFile.mockImplementation(() => ({
      rows: 1200,
      parsedData: { data: dailyRows(1200) },
    }));
  });

  it('surfaces a blocking preflight when CV is on but no date column is selected', () => {
    mockState.dataConfig = { dateColumn: null as never, groupColumn: null };
    render(<TrainTestSplitPanel />);
    const alert = screen.getByTestId('walk-forward-no-date-column');
    expect(alert).toHaveAttribute('role', 'alert');
    expect(alert.textContent).toMatch(/needs a date column/i);
  });

  it('surfaces a blocking preflight when the date column is not parseable', () => {
    mockState.dataConfig = { dateColumn: 'date', groupColumn: null };
    mockState.getSelectedFile.mockImplementation(() => ({
      rows: 3,
      parsedData: { data: [{ date: 'not-a-date', y: 1 }, { date: 'nope', y: 2 }] },
    }));
    render(<TrainTestSplitPanel />);
    const alert = screen.getByTestId('walk-forward-no-date-column');
    expect(alert.textContent).toMatch(/could not be parsed/i);
  });

  it('shows no walk-forward date-column alert when a parseable column is present', () => {
    render(<TrainTestSplitPanel />);
    expect(screen.queryByTestId('walk-forward-no-date-column')).toBeNull();
  });
});

// ---------------------------------------------------------------
// Section C — explicit-date completeness + override (panel UI)
// ---------------------------------------------------------------

describe('TrainTestSplitPanel — explicit-date validation + override (Section C)', () => {
  beforeEach(() => {
    vi.clearAllMocks();
    mockState.dataConfig = { dateColumn: 'date', groupColumn: null };
    mockState.getSelectedFile.mockImplementation(() => ({
      rows: 1200,
      parsedData: { data: dailyRows(1200) },
    }));
  });

  it('warns that all four dates are required when explicit dates are incomplete', () => {
    mockState.timeSeriesSplitConfig = {
      ...baseTsConfig,
      cvEnabled: false,
      useExplicitDates: true,
      trainStartDate: '2024-01-01',
      // train end / test start / test end deliberately missing
    };
    render(<TrainTestSplitPanel />);
    const alert = screen.getByTestId('explicit-dates-incomplete');
    expect(alert).toHaveAttribute('role', 'alert');
    expect(alert.textContent).toMatch(/all four dates/i);
    // Incomplete -> no "Dates configured" confirmation, no override badge.
    expect(screen.queryByTestId('explicit-dates-configured')).toBeNull();
    expect(screen.queryByTestId('proportion-overridden-badge')).toBeNull();
  });

  it('confirms + overrides the proportion when all four dates are filled', () => {
    mockState.timeSeriesSplitConfig = {
      ...baseTsConfig,
      cvEnabled: false,
      useExplicitDates: true,
      trainStartDate: '2024-01-01',
      trainEndDate: '2024-09-30',
      testStartDate: '2024-10-01',
      testEndDate: '2024-12-31',
    };
    render(<TrainTestSplitPanel />);
    expect(screen.getByTestId('explicit-dates-configured')).toBeInTheDocument();
    expect(screen.getByTestId('proportion-overridden-badge')).toBeInTheDocument();
    // Proportion input is disabled while explicit dates are active.
    expect(screen.getByLabelText(/Train set percentage/i)).toBeDisabled();
    expect(screen.queryByTestId('explicit-dates-incomplete')).toBeNull();
  });

  it('disables the explicit-dates toggle when the date column is not parseable', () => {
    mockState.timeSeriesSplitConfig = { ...baseTsConfig, cvEnabled: false };
    mockState.getSelectedFile.mockImplementation(() => ({
      rows: 2,
      parsedData: { data: [{ date: 'x', y: 1 }, { date: 'y', y: 2 }] },
    }));
    render(<TrainTestSplitPanel />);
    expect(screen.getByTestId('explicit-dates-unparseable')).toBeInTheDocument();
    expect(
      screen.getByLabelText(/Use explicit date boundaries/i),
    ).toBeDisabled();
  });
});
