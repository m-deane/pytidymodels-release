/**
 * The Target input only matters for objective 'target' (py_optimize/search.py).
 * The panel must offer that objective and must not post target otherwise.
 */

import { describe, it, expect, vi, beforeEach } from 'vitest';
import { render, screen, fireEvent, waitFor } from '@testing-library/react';
import '@testing-library/jest-dom';

vi.mock('../../../../api/whatif', async (importOriginal) => {
  const actual = await importOriginal<typeof import('../../../../api/whatif')>();
  return { ...actual, optimizeInputs: vi.fn() };
});

import { OptimisePanel } from '../OptimisePanel';
import { resetScenarioSessions } from '../../../../store/scenarioSessionStore';
import { optimizeInputs, type FeatureInfo, type OptimizeResponse } from '../../../../api/whatif';

const features: FeatureInfo[] = [
  { name: 'x', type: 'numeric', min: 0, max: 5, mean: 1, available: true },
];

const RESPONSE: OptimizeResponse = {
  best_inputs: { x: 3 },
  predicted: 7,
  baseline_predicted: 2,
  improvement: 5,
  history: [],
  n_evals: 2,
  converged: true,
  method: 'linprog',
  warnings: [],
  sign_check: [],
  model_id: 'wf',
};

function renderPanel() {
  render(
    <OptimisePanel
      workflowId="job-1"
      modelId="wf"
      features={features}
      baselineFeatures={{ x: 1 }}
      outcome="y"
    />,
  );
  // Nothing starts in the search: the analyst ticks the inputs they can change.
  fireEvent.click(screen.getByLabelText('Include x'));
}

describe('OptimisePanel target objective', () => {
  beforeEach(() => {
    vi.mocked(optimizeInputs).mockReset();
    resetScenarioSessions();
    vi.mocked(optimizeInputs).mockResolvedValue(RESPONSE);
  });

  it('hides Target for maximize and does not post it', async () => {
    renderPanel();
    expect(screen.queryByLabelText('Optimise target')).not.toBeInTheDocument();
    fireEvent.click(screen.getByTestId('optimise-run'));
    await waitFor(() => expect(optimizeInputs).toHaveBeenCalledTimes(1));
    const arg = vi.mocked(optimizeInputs).mock.calls[0][0];
    expect(arg.objective).toBe('maximize');
    expect(arg.target).toBeUndefined();
  });

  it('offers Hit target, shows the input, and posts objective target with the value', async () => {
    renderPanel();
    fireEvent.change(screen.getByLabelText('Select optimisation objective'), {
      target: { value: 'target' },
    });
    fireEvent.change(screen.getByLabelText('Optimise target'), { target: { value: '7' } });
    fireEvent.click(screen.getByTestId('optimise-run'));
    await waitFor(() => expect(optimizeInputs).toHaveBeenCalledTimes(1));
    const arg = vi.mocked(optimizeInputs).mock.calls[0][0];
    expect(arg.objective).toBe('target');
    expect(arg.target).toBe(7);
  });

  it('does not post a stale target after switching back to minimize', async () => {
    renderPanel();
    const select = screen.getByLabelText('Select optimisation objective');
    fireEvent.change(select, { target: { value: 'target' } });
    fireEvent.change(screen.getByLabelText('Optimise target'), { target: { value: '7' } });
    fireEvent.change(select, { target: { value: 'minimize' } });
    fireEvent.click(screen.getByTestId('optimise-run'));
    await waitFor(() => expect(optimizeInputs).toHaveBeenCalledTimes(1));
    const arg = vi.mocked(optimizeInputs).mock.calls[0][0];
    expect(arg.objective).toBe('minimize');
    expect(arg.target).toBeUndefined();
  });
});
