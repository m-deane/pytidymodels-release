/**
 * EnsembleBuilder: request shape per ensemble kind and rendering of the
 * server's member / ensemble metrics, weights and interval coverage.
 */
import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest';
import { render, screen, cleanup, fireEvent } from '@testing-library/react';
import '@testing-library/jest-dom';

const build = vi.hoisted(() => vi.fn());
vi.mock('../../../api/diagnostics', () => ({ buildEnsemble: build }));

import { EnsembleBuilder } from '../EnsembleBuilder';

beforeEach(() => build.mockReset());
afterEach(cleanup);

describe('EnsembleBuilder', () => {
  it('sends a median average with interval alpha and renders metrics', async () => {
    build.mockResolvedValue({
      kind: 'simple',
      eval_split: 'test',
      member_metrics: [
        { model: 'lin', rmse: 1.1, mae: 0.9, r_squared: 0.8, n: 20 },
        { model: 'tree', rmse: 1.4, mae: 1.0, r_squared: 0.7, n: 20 },
      ],
      ensemble_metrics: { rmse: 1.0, mae: 0.8, r_squared: 0.82, n: 20 },
      weights: [{ model: 'lin', weight: 0.5 }, { model: 'tree', weight: 0.5 }],
      interval: { alpha: 0.1, coverage: 0.9, mean_width: 2.5 },
      warnings: [],
    });
    render(<EnsembleBuilder jobId="job1" modelIds={['lin', 'tree']} />);
    fireEvent.change(screen.getByLabelText('Average type'), { target: { value: 'median' } });
    fireEvent.change(screen.getByLabelText('Interval alpha'), { target: { value: '0.1' } });
    fireEvent.click(screen.getByRole('button', { name: 'Build ensemble' }));

    expect(await screen.findByTestId('ensemble-result')).toBeInTheDocument();
    expect(build).toHaveBeenCalledWith({
      workflow_id: 'job1',
      model_ids: ['lin', 'tree'],
      kind: 'simple',
      type: 'median',
      alpha: 0.1,
    });
    expect(screen.getByRole('table', { name: 'Member and ensemble metrics' })).toHaveTextContent('ENSEMBLE');
    expect(screen.getByText(/90% interval coverage 90.0%/)).toBeInTheDocument();
  });

  it('sends the chosen meta-learner for stacking and shows its warnings', async () => {
    build.mockResolvedValue({
      kind: 'stack',
      eval_split: 'test',
      member_metrics: [],
      ensemble_metrics: { rmse: 1, mae: 1, r_squared: 0.5, n: 10 },
      weights: [],
      warnings: ['The meta-learner (rand_forest) has no linear blend weights'],
    });
    render(<EnsembleBuilder jobId="job1" modelIds={['lin', 'tree']} />);
    fireEvent.change(screen.getByLabelText('Ensemble kind'), { target: { value: 'stack' } });
    fireEvent.change(screen.getByLabelText('Meta-learner'), { target: { value: 'rand_forest' } });
    fireEvent.click(screen.getByRole('button', { name: 'Build ensemble' }));
    expect(await screen.findByText(/no linear blend weights/)).toBeInTheDocument();
    expect(build).toHaveBeenCalledWith(expect.objectContaining({ kind: 'stack', meta_learner: 'rand_forest' }));
    expect(screen.getByText(/out-of-fold member predictions/)).toBeInTheDocument();
  });

  it('sends nested weighted ensembles and renders per-group accuracy', async () => {
    build.mockResolvedValue({
      kind: 'nested',
      eval_split: 'test',
      nested_type: 'weighted',
      weights: [{ region: 'north', model: 'lin', weight: 1 }],
      accuracy: [{ region: 'north', model: 'ensemble', rmse: 0.7 }],
      warnings: [],
    });
    render(<EnsembleBuilder jobId="job1" modelIds={['lin', 'tree']} />);
    fireEvent.change(screen.getByLabelText('Ensemble kind'), { target: { value: 'nested' } });
    fireEvent.change(screen.getByLabelText('Nested type'), { target: { value: 'weighted' } });
    fireEvent.click(screen.getByRole('button', { name: 'Build ensemble' }));
    expect(await screen.findByRole('table', { name: 'Per-group accuracy' })).toHaveTextContent('north');
    expect(build).toHaveBeenCalledWith(expect.objectContaining({ kind: 'nested', nested_type: 'weighted' }));
  });

  it('needs two members and shows server errors', async () => {
    build.mockRejectedValueOnce(new Error('Models not found'));
    render(<EnsembleBuilder jobId="job1" modelIds={['lin', 'tree']} />);
    fireEvent.click(screen.getByLabelText('tree'));
    expect(screen.getByRole('button', { name: 'Build ensemble' })).toBeDisabled();
    fireEvent.click(screen.getByLabelText('tree'));
    fireEvent.click(screen.getByRole('button', { name: 'Build ensemble' }));
    expect(await screen.findByRole('alert')).toHaveTextContent('Models not found');
  });
});
