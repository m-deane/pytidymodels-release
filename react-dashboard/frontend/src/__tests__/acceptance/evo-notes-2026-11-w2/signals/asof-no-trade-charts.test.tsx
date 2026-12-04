/**
 * S1: a variant with no simulated trades does not draw empty trade charts.
 *
 * In the recorded job (asofRecordedRun.ts) the null forward curve passes no entry
 * horizon, so no trades are simulated. The backend still answers the "Equity
 * curve" and "Drawdown" figure requests for that variant, with no traces at all,
 * and the panel draws two blank sets of axes. Done when those two charts either
 * say there are no trades or are left out, while charts that have data still draw.
 */
import { afterEach, describe, expect, it, vi } from 'vitest';
import '@testing-library/jest-dom';
import { cleanup, render, screen, waitFor, within } from '@testing-library/react';

vi.mock('react-plotly.js', () => ({
  default: (props: { data: unknown[] }) => <div data-testid="plotly" data-traces={props.data.length} />,
}));

const figureRequests: Array<{ kind: string; variant?: string }> = [];

vi.mock('../../../../api/signals', async () => {
  const actual = await vi.importActual<typeof import('../../../../api/signals')>('../../../../api/signals');
  const { RECORDED_ASOF_FIGURES } = await import('./asofRecordedRun');
  return {
    ...actual,
    getSignalsFigure: (_jobId: string, kind: string, variant?: string) => {
      figureRequests.push({ kind, variant });
      if (variant === 'null' && kind === 'equity_curve') return Promise.resolve(RECORDED_ASOF_FIGURES.null_equity_curve);
      if (variant === 'null' && kind === 'drawdown') return Promise.resolve(RECORDED_ASOF_FIGURES.null_drawdown);
      // Every other chart has data; one recorded figure with two traces stands in for them.
      return Promise.resolve(RECORDED_ASOF_FIGURES.planted_equity_curve);
    },
  };
});

import { AsofVariantView } from '../../../../features/dashboard/AsofWorkflowPanel';
import { RECORDED_ASOF_FIGURES, RECORDED_ASOF_RESULT } from './asofRecordedRun';

const nullVariant = RECORDED_ASOF_RESULT.variants.null;

afterEach(() => {
  cleanup();
  figureRequests.length = 0;
});

describe('as-of charts for a variant without trades', () => {
  it('shows no empty equity or drawdown axes', async () => {
    expect(nullVariant.trade.status).toBe('no_entry_horizon');
    expect(RECORDED_ASOF_FIGURES.null_equity_curve.figure.data).toHaveLength(0);
    expect(RECORDED_ASOF_FIGURES.null_drawdown.figure.data).toHaveLength(0);

    render(<AsofVariantView variant="null" data={nullVariant} jobId="recorded-job" />);

    // Charts with data draw as before.
    const errorChart = await screen.findByTestId('signal-chart-null-error_by_horizon');
    await waitFor(() => expect(within(errorChart).getByTestId('plotly')).toHaveAttribute('data-traces', '2'));
    await waitFor(() => expect(screen.queryAllByText('Loading chart…')).toHaveLength(0));

    for (const kind of ['equity_curve', 'drawdown']) {
      const figure = screen.queryByTestId(`signal-chart-null-${kind}`);
      if (figure === null) continue; // left out altogether: nothing empty to show
      expect(within(figure).queryByTestId('plotly'), `${kind}: a plot with no traces`).toBeNull();
      expect(figure).toHaveTextContent(/no trades/i);
    }
  });
});
