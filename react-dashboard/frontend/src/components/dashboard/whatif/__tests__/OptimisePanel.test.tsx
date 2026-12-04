/**
 * Optimise panel posts the selected bounds and renders the best row.
 */

import { describe, it, expect, vi, beforeEach } from 'vitest';
import { render, screen, fireEvent, waitFor } from '@testing-library/react';
import '@testing-library/jest-dom';

vi.mock('../../../../api/whatif', async (importOriginal) => {
  const actual = await importOriginal<typeof import('../../../../api/whatif')>();
  return {
    ...actual,
    optimizeInputs: vi.fn(),
  };
});

import { OptimisePanel } from '../OptimisePanel';
import { optimizeInputs, type FeatureInfo, type OptimizeResponse } from '../../../../api/whatif';
import { resetScenarioSessions } from '../../../../store/scenarioSessionStore';

const features: FeatureInfo[] = [
  { name: 'x', type: 'numeric', min: 0, max: 5, mean: 1, available: true },
  { name: 'note', type: 'categorical', categories: ['a', 'b'] },
];

const RESPONSE: OptimizeResponse = {
  best_inputs: { x: 5 },
  predicted: 10,
  baseline_predicted: 2,
  improvement: 8,
  history: [
    { eval: 0, predicted: 2 },
    { eval: 1, predicted: 10 },
  ],
  n_evals: 2,
  converged: true,
  method: 'linprog',
  warnings: [],
  sign_check: [],
  model_id: 'wf_linear',
};

describe('OptimisePanel', () => {
  beforeEach(() => {
    vi.mocked(optimizeInputs).mockReset();
    resetScenarioSessions();
  });

  it('posts training bounds and shows the recommended value', async () => {
    vi.mocked(optimizeInputs).mockResolvedValue(RESPONSE);

    render(
      <OptimisePanel
        workflowId="job-1"
        modelId="wf_linear"
        features={features}
        baselineFeatures={{ x: 1, note: 'a' }}
        outcome="y"
      />,
    );

    expect(screen.getByText('Optimise')).toBeInTheDocument();
    fireEvent.click(screen.getByLabelText('Include x'));
    fireEvent.click(screen.getByTestId('optimise-run'));

    await waitFor(() => expect(optimizeInputs).toHaveBeenCalledTimes(1));
    const arg = vi.mocked(optimizeInputs).mock.calls[0][0];
    expect(arg.workflow_id).toBe('job-1');
    expect(arg.group_val).toBeNull();
    expect(arg.objective).toBe('maximize');
    expect(arg.decision_vars).toEqual({ x: { low: 0, high: 5 } });
    expect(arg.baseline).toEqual({ x: 1, note: 'a' });

    await waitFor(() => expect(screen.getByTestId('optimise-best-x')).toHaveTextContent('5.000'));
    expect(screen.getByText('10.000')).toBeInTheDocument();
  });

  it('does not invent bounds when the training range is unavailable', () => {
    render(
      <OptimisePanel
        workflowId="job-1"
        features={[{ name: 'x', type: 'numeric', available: false }]}
        baselineFeatures={{ x: 1 }}
        outcome="y"
      />,
    );

    expect(screen.getByLabelText('x low')).toHaveValue('');
    expect(screen.getByTestId('optimise-run')).toBeDisabled();
  });
});
