/**
 * S1: a finished as-of run is still on screen after leaving the Signals tab and coming back.
 *
 * Dashboard tabs are mounted only while they are open, so leaving Signals
 * unmounts the as-of panel. Today the panel then starts again from "No as-of
 * results yet": a run that took a minute or more is gone, and running the same
 * settings again scores the holdout a second time. Done when the panel, mounted
 * again, shows the finished run without starting another job.
 *
 * Only the network boundary (api/signals) and Plotly are replaced; the job result
 * is a recorded run on the GDIST FVM generator (see asofRecordedRun.ts).
 */
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import '@testing-library/jest-dom';
import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react';

vi.mock('react-plotly.js', () => ({
  default: (props: { data: unknown[] }) => <div data-testid="plotly" data-traces={props.data.length} />,
}));

const startRun = vi.fn();
const waitForJob = vi.fn();

vi.mock('../../../../api/signals', async () => {
  const actual = await vi.importActual<typeof import('../../../../api/signals')>('../../../../api/signals');
  const { RECORDED_ASOF_FIGURES } = await import('./asofRecordedRun');
  return {
    ...actual,
    getAsofOptions: () =>
      Promise.resolve({
        label: actual.SIGNAL_LABEL,
        generator_available: true,
        candidates: [],
        figure_kinds: [],
        variants: ['planted', 'null'],
        assumptions: [],
        trade_param_keys: [...actual.ASOF_TRADE_KEYS],
      }),
    startAsofRun: (...args: unknown[]) => startRun(...args),
    waitForAsofJob: (...args: unknown[]) => waitForJob(...args),
    getSignalsFigure: () => Promise.resolve(RECORDED_ASOF_FIGURES.planted_equity_curve),
  };
});

import { AsofWorkflowPanel } from '../../../../features/dashboard/AsofWorkflowPanel';
import { RECORDED_ASOF_RESULT } from './asofRecordedRun';

beforeEach(() => {
  startRun.mockReset();
  waitForJob.mockReset();
  startRun.mockResolvedValue({ job_id: 'recorded-job', status: 'pending' });
  waitForJob.mockResolvedValue(RECORDED_ASOF_RESULT);
});

afterEach(() => {
  cleanup();
});

describe('as-of panel after leaving the tab', () => {
  it('shows the finished run again without starting another job', async () => {
    const first = render(<AsofWorkflowPanel />);
    fireEvent.click(await screen.findByTestId('asof-run'));
    await waitFor(() => expect(screen.getByTestId('asof-comparison')).toBeInTheDocument());
    expect(screen.getByTestId('asof-selection-planted')).toHaveTextContent('ARIMA + XGBoost (chosen)');
    expect(startRun).toHaveBeenCalledTimes(1);

    first.unmount(); // the user opens another dashboard tab

    render(<AsofWorkflowPanel />); // and comes back to Signals
    await waitFor(() => expect(screen.getByTestId('asof-comparison')).toBeInTheDocument());
    expect(screen.getByTestId('asof-selection-planted')).toHaveTextContent('ARIMA + XGBoost (chosen)');
    expect(screen.queryByText('No as-of results yet')).not.toBeInTheDocument();
    expect(startRun).toHaveBeenCalledTimes(1);
  });
});
