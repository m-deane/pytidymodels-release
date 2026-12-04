/**
 * B2: the backend returns curves.ecdf_residuals as the negative-residual block
 * followed by the positive block, each block's ecdf starting near 0. Plotted as
 * one line in that order, the trace jumps back from (-max, 1) to the start of
 * the positive block. The panel must order the points by residual (x).
 */
import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest';
import { render, screen, cleanup } from '@testing-library/react';
import '@testing-library/jest-dom';

vi.mock('../../charts/SafePlot', () => ({
  SafePlot: (props: { data?: unknown; layout?: { title?: { text?: string } } }) => (
    <div data-testid="plot" data-traces={JSON.stringify(props.data ?? [])}>
      {props.layout?.title?.text}
    </div>
  ),
}));

const api = vi.hoisted(() => ({
  getDiagnosticsCapabilities: vi.fn(),
  getInfluence: vi.fn(),
  getCurves: vi.fn(),
  getRules: vi.fn(),
}));
vi.mock('../../../api/diagnostics', async () => {
  const actual = await vi.importActual<typeof import('../../../api/diagnostics')>('../../../api/diagnostics');
  return { ...actual, ...api };
});
vi.mock('../../../api/whatif', () => ({ whatIfSensitivity: vi.fn() }));

import { ModelDiagnosticsPanel } from '../ModelDiagnosticsPanel';

beforeEach(() => {
  Object.values(api).forEach((fn) => fn.mockReset());
  api.getDiagnosticsCapabilities.mockResolvedValue({
    model_id: 'lin',
    model_type: 'linear_reg',
    engine: 'sklearn',
    mode: 'regression',
    has_influence: false,
    supports_rules: false,
    n_trees: 0,
    splits: ['test', 'train'],
  });
  // Backend order: negative block (moving away from zero), then positive block,
  // each block's ecdf restarting near 0.
  api.getCurves.mockResolvedValue({
    model_id: 'lin',
    split: 'test',
    n: 6,
    mode: 'regression',
    curves: {
      ecdf: {
        points: [
          { residual: -1, ecdf: 0.1 },
          { residual: -2, ecdf: 0.3 },
          { residual: -3, ecdf: 0.5 },
          { residual: 1, ecdf: 0.1 },
          { residual: 2, ecdf: 0.3 },
          { residual: 3, ecdf: 0.5 },
        ],
        attrs: {},
      },
    },
    errors: {},
    trend_score: null,
  });
});

afterEach(cleanup);

describe('residual ECDF ordering', () => {
  it('plots ecdf points sorted by residual with x non-decreasing', async () => {
    render(<ModelDiagnosticsPanel jobId="job1" modelId="lin" />);
    const panel = await screen.findByTestId('curve-ecdf');
    const traces = JSON.parse(panel.querySelector('[data-testid="plot"]')!.getAttribute('data-traces')!);
    const x: number[] = traces[0].x;
    const y: number[] = traces[0].y;
    expect(x).toHaveLength(6);
    for (let i = 1; i < x.length; i += 1) expect(x[i]).toBeGreaterThanOrEqual(x[i - 1]);
    // y stays paired with its x after sorting
    expect(x.map((v, i) => [v, y[i]])).toContainEqual([1, 0.1]);
    expect(x.map((v, i) => [v, y[i]])).toContainEqual([-1, 0.1]);
  });
});
