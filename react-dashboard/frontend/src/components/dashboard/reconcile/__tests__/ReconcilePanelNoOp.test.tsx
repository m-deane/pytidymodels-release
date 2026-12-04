/**
 * L3 / U29 on the mounted panel. Only the reconcile API boundary and the
 * results store are replaced; the panel, its helpers and the workflow store
 * are real.
 */
import { describe, it, expect, vi, beforeEach } from 'vitest';
import { render, screen, fireEvent } from '@testing-library/react';
import '@testing-library/jest-dom';
import type { CompareReconcileResult, ReconcileResult } from '../../../../types';

const runReconciliationMock = vi.fn();
const compareReconciliationMock = vi.fn();
vi.mock('../../../../api/reconcile', () => ({
  getReconcileMethods: vi.fn(() =>
    Promise.resolve([{ name: 'bottom_up' }, { name: 'top_down' }, { name: 'mint_ols' }]),
  ),
  runReconciliation: (req: unknown) => runReconciliationMock(req),
  compareReconciliation: (req: unknown) => compareReconciliationMock(req),
  checkCoherence: vi.fn(),
}));

vi.mock('../../../../store/resultsStore', () => ({
  useResultsStore: () => ({
    results: [{ id: 'r1', jobId: 'job-nested', name: 'Nested run', groupColumns: ['country'] }],
  }),
}));

import { ReconcilePanel } from '../ReconcilePanel';

const base = { Total: [300, 330], Algeria: [100, 110], Denmark: [200, 220] };
const shape = { is_coherent: true, coherence_score: 1, n_series: 3, n_bottom: 2, levels: ['total', 'country'] };
const still = (method: string): ReconcileResult => ({
  ...shape,
  method,
  base_forecasts: base,
  reconciled_forecasts: base,
  adjustment_magnitude: { Total: 0, Algeria: 1e-13, Denmark: 0 },
});
const moved = (method: string): ReconcileResult => ({
  ...shape,
  method,
  base_forecasts: base,
  reconciled_forecasts: { Total: [300, 330], Algeria: [116, 126], Denmark: [184, 204] },
  adjustment_magnitude: { Total: 0, Algeria: 16, Denmark: 16 },
});

async function reconcile() {
  fireEvent.click(screen.getByRole('button', { name: 'Reconcile' }));
  // The view button and the action button now share the name; the action is the last one.
  const buttons = screen.getAllByRole('button', { name: 'Reconcile' });
  fireEvent.click(buttons[buttons.length - 1]);
}

describe('Reconcile panel: a result that changed nothing', () => {
  beforeEach(() => {
    runReconciliationMock.mockReset();
    compareReconciliationMock.mockReset();
  });

  it('gives the settings the full width until there is output', async () => {
    runReconciliationMock.mockResolvedValue(moved('top_down'));
    render(<ReconcilePanel />);
    expect(screen.getByTestId('reconcile-layout').className).not.toContain('ipad-reconcile-split');
    expect(screen.getByTestId('reconcile-fields').className).toContain('sm:grid-cols-3');
    // The run's own group column is filled in, so the action is ready.
    expect(screen.getByLabelText('Group columns, comma-separated')).toHaveValue('country');

    await reconcile();
    await screen.findByText('Total adjustment');
    expect(screen.getByTestId('reconcile-layout').className).toContain('ipad-reconcile-split');
    expect(screen.getByTestId('reconcile-fields').className).not.toContain('sm:grid-cols-3');
  });

  it('says why nothing moved and stops offering Compare Methods', async () => {
    runReconciliationMock.mockResolvedValue(still('bottom_up'));
    render(<ReconcilePanel />);
    expect(screen.getByRole('button', { name: 'Compare Methods' })).toBeInTheDocument();

    await reconcile();
    const note = await screen.findByTestId('reconcile-nothing-to-do');
    expect(note).toHaveTextContent('The total here is the sum of the group forecasts, so there is nothing to reconcile.');
    expect(note).toHaveTextContent('Reconciliation needs a separate forecast of the total (or of a middle level).');
    expect(screen.queryByRole('button', { name: 'Compare Methods' })).not.toBeInTheDocument();
    expect(screen.queryByRole('button', { name: 'Compare All' })).not.toBeInTheDocument();
  });

  it('keeps Compare Methods and shows no such note when a series moved', async () => {
    runReconciliationMock.mockResolvedValue(moved('top_down'));
    render(<ReconcilePanel />);
    await reconcile();
    await screen.findByText('Total adjustment');
    expect(screen.queryByTestId('reconcile-nothing-to-do')).not.toBeInTheDocument();
    expect(screen.getByRole('button', { name: 'Compare Methods' })).toBeInTheDocument();
  });

  it('offers Compare Methods again once a setting is edited', async () => {
    runReconciliationMock.mockResolvedValue(still('bottom_up'));
    render(<ReconcilePanel />);
    await reconcile();
    await screen.findByTestId('reconcile-nothing-to-do');
    fireEvent.change(screen.getByLabelText('Total series name'), { target: { value: 'All countries' } });
    expect(screen.queryByTestId('reconcile-nothing-to-do')).not.toBeInTheDocument();
    expect(screen.getByRole('button', { name: 'Compare Methods' })).toBeInTheDocument();
  });

  it('leaves the comparison view when every compared method changed nothing', async () => {
    const compare: CompareReconcileResult = {
      methods: ['bottom_up', 'mint_ols'],
      results: { bottom_up: still('bottom_up'), mint_ols: still('mint_ols') },
      summary: {
        methods_compared: ['bottom_up', 'mint_ols'],
        coherent_methods: ['bottom_up', 'mint_ols'],
        total_adjustment: { bottom_up: 0, mint_ols: 1e-13 },
      },
    };
    compareReconciliationMock.mockResolvedValue(compare);
    render(<ReconcilePanel />);
    fireEvent.click(screen.getByRole('button', { name: 'Compare Methods' }));
    fireEvent.click(screen.getByRole('button', { name: 'Compare All' }));
    await screen.findByTestId('reconcile-nothing-to-do');
    expect(screen.queryByRole('button', { name: 'Compare All' })).not.toBeInTheDocument();
    expect(screen.queryByRole('button', { name: 'Compare Methods' })).not.toBeInTheDocument();
  });
});
