/**
 * All-pairs significance: one request tests every pair, the table shows the
 * Holm-adjusted p-values the backend returned, and a refused pair shows its
 * reason and never a number.
 *
 * The matrix payload has the shape the backend returns for a three-model run
 * in which one model was scored on fewer test rows; the adjusted values are
 * Holm's adjustment of the two raw p-values. Only the fetch layer is stubbed.
 */

import { describe, it, expect, vi, afterEach } from 'vitest';
import { render, screen, fireEvent, waitFor, within } from '@testing-library/react';
import '@testing-library/jest-dom';

import { SignificancePanel } from '../SignificancePanel';
import { pairOf, refusedPairs, testedPairs } from '../significanceHelpers';
import type { SignificanceMatrixPair } from '../../../../api/significance';

const LINEAR = 'formula_1_linear_reg';
const FOREST = 'formula_1_rand_forest';
const ARIMA = 'formula_1_arima_reg';
const REASON =
  'The two models were scored on different test rows (formula_1_rand_forest: 34 predictions, formula_1_arima_reg: 39; 5 dates are not shared), so their errors cannot be paired.';

const OPTIONS = {
  models: [
    { model_id: LINEAR, model_type: 'linear_reg', forecast_kind: 'row', n_test: { '': 39 } },
    { model_id: FOREST, model_type: 'rand_forest', forecast_kind: 'row', n_test: { '': 34 } },
    { model_id: ARIMA, model_type: 'arima_reg', forecast_kind: 'window', n_test: { '': 39 } },
  ],
  groups: [],
  group_required: false,
};

const PAIRS: SignificanceMatrixPair[] = [
  {
    model_a: LINEAR,
    model_b: FOREST,
    status: 'tested',
    statistic: 1.9,
    p_value: 0.03,
    p_adjusted: 0.06,
    significant: false,
    n: 34,
    lower_loss_model: FOREST,
    overlap_note: null,
  },
  {
    model_a: LINEAR,
    model_b: ARIMA,
    status: 'tested',
    statistic: -3.4,
    p_value: 0.002,
    p_adjusted: 0.004,
    significant: true,
    n: 39,
    lower_loss_model: LINEAR,
    overlap_note: 'formula_1_arima_reg forecasts the whole test window.',
  },
  { model_a: FOREST, model_b: ARIMA, status: 'refused', reason: REASON },
];

const MATRIX = {
  group: null,
  h: 1,
  loss: 'squared',
  alpha: 0.05,
  adjustment: 'holm',
  models: [LINEAR, FOREST, ARIMA],
  pairs: PAIRS,
  n_tested: 2,
  n_refused: 1,
};

type Reply = { status: number; body: unknown };

function stubFetch(matrix: Reply) {
  const calls: URL[] = [];
  vi.stubGlobal(
    'fetch',
    vi.fn(async (input: RequestInfo | URL) => {
      const url = new URL(String(input), 'http://localhost');
      calls.push(url);
      const reply = url.pathname.endsWith('/options') ? { status: 200, body: OPTIONS } : matrix;
      return new Response(JSON.stringify(reply.body), {
        status: reply.status,
        headers: { 'Content-Type': 'application/json' },
      });
    }),
  );
  return () => calls.filter((u) => u.pathname.endsWith('/diebold-mariano/matrix'));
}

afterEach(() => {
  vi.unstubAllGlobals();
});

describe('all-pairs significance', () => {
  it('reads a pair in either order and splits tested from refused', () => {
    expect(pairOf(PAIRS, ARIMA, LINEAR)).toBe(PAIRS[1]);
    expect(pairOf(PAIRS, LINEAR, LINEAR)).toBeUndefined();
    expect(testedPairs(PAIRS)).toEqual([PAIRS[0], PAIRS[1]]);
    expect(refusedPairs(PAIRS)).toEqual([PAIRS[2]]);
  });

  it('tests every pair with the chosen horizon and loss and shows adjusted p-values', async () => {
    const matrixCalls = stubFetch({ status: 200, body: MATRIX });
    render(<SignificancePanel jobId="job-1" />);

    // The pair picker is still there, and nothing is tested until asked.
    expect(await screen.findByLabelText('Model A')).toBeInTheDocument();
    expect(screen.getByRole('button', { name: 'Run test' })).toBeInTheDocument();
    expect(matrixCalls()).toHaveLength(0);

    fireEvent.change(screen.getByLabelText('Horizon (h)'), { target: { value: '2' } });
    fireEvent.change(screen.getByLabelText('Loss'), { target: { value: 'absolute' } });
    fireEvent.click(screen.getByRole('button', { name: 'Test all pairs' }));

    const table = await screen.findByTestId('significance-matrix-table');
    const [call] = matrixCalls();
    expect(call.pathname).toBe('/api/results/job-1/diebold-mariano/matrix');
    expect(call.searchParams.get('h')).toBe('2');
    expect(call.searchParams.get('loss')).toBe('absolute');
    expect(call.searchParams.has('group')).toBe(false);

    // Three models: six off-diagonal cells, each pair shown on both sides.
    const cells = within(table).getAllByTestId('significance-matrix-cell');
    expect(cells).toHaveLength(6);
    const texts = cells.map((c) => c.textContent);
    expect(texts.filter((t) => t?.startsWith('0.0600'))).toHaveLength(2);
    expect(texts.filter((t) => t?.startsWith('0.0040'))).toHaveLength(2);
    expect(cells.filter((c) => c.dataset.significant === 'true')).toHaveLength(2);
    // The adjusted value is shown, not the raw 0.03 that would have passed at 5%.
    expect(within(table).queryByText(/0\.0300/)).not.toBeInTheDocument();

    expect(screen.getByTestId('significance-matrix-summary')).toHaveTextContent(
      '1 of 2 tested pairs differ significantly at 5% after the Holm adjustment. 1 pair has no result; the reason is listed below.',
    );
    const rows = screen.getAllByTestId('significance-matrix-pair-row');
    expect(rows).toHaveLength(2);
    expect(rows[0]).toHaveTextContent(`${LINEAR} vs ${FOREST}`);
    expect(rows[0]).toHaveTextContent('0.0300');
    expect(rows[0]).toHaveTextContent('0.0600');
    expect(screen.getByTestId('significance-matrix-overlap')).toBeInTheDocument();
  });

  it('shows a refused pair as its reason and never as a number', async () => {
    stubFetch({ status: 200, body: MATRIX });
    render(<SignificancePanel jobId="job-1" />);
    fireEvent.click(await screen.findByRole('button', { name: 'Test all pairs' }));

    const table = await screen.findByTestId('significance-matrix-table');
    const refusedCells = within(table)
      .getAllByTestId('significance-matrix-cell')
      .filter((c) => c.dataset.status === 'refused');
    expect(refusedCells).toHaveLength(2);
    for (const cell of refusedCells) {
      expect(cell).toHaveTextContent(/^No result$/);
      expect(cell.textContent).not.toMatch(/\d/);
    }
    const list = screen.getByTestId('significance-matrix-refused');
    expect(list).toHaveTextContent(`No result for ${FOREST} vs ${ARIMA}:`);
    expect(list).toHaveTextContent(REASON);
    expect(
      screen.getAllByTestId('significance-matrix-pair-row').some((r) => r.textContent?.includes(`${FOREST} vs ${ARIMA}`)),
    ).toBe(false);
  });

  it('drops the table when the horizon changes, and shows a whole-request refusal as text', async () => {
    const matrixCalls = stubFetch({ status: 200, body: MATRIX });
    const { unmount } = render(<SignificancePanel jobId="job-1" />);
    fireEvent.click(await screen.findByRole('button', { name: 'Test all pairs' }));
    await screen.findByTestId('significance-matrix-table');
    fireEvent.change(screen.getByLabelText('Horizon (h)'), { target: { value: '3' } });
    expect(screen.queryByTestId('significance-matrix')).not.toBeInTheDocument();
    expect(matrixCalls()).toHaveLength(1);
    unmount();
    vi.unstubAllGlobals();

    stubFetch({
      status: 422,
      body: { detail: 'This run has 14 models with test predictions. The all-pairs table covers at most 12 models; compare two models at a time instead.' },
    });
    render(<SignificancePanel jobId="job-2" />);
    fireEvent.click(await screen.findByRole('button', { name: 'Test all pairs' }));
    await waitFor(() =>
      expect(screen.getByTestId('significance-matrix-refusal')).toHaveTextContent(
        'No result: This run has 14 models with test predictions.',
      ),
    );
    expect(screen.queryByTestId('significance-matrix-table')).not.toBeInTheDocument();
  });
});
