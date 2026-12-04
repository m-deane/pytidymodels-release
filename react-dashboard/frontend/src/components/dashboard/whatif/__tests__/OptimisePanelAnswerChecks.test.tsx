/**
 * Optimise panel: nothing starts in the search, the answer is checked against
 * what the model has seen, and the work survives leaving the tab.
 */

import { describe, it, expect, vi, beforeEach } from 'vitest';
import { render, screen, fireEvent, waitFor } from '@testing-library/react';
import '@testing-library/jest-dom';

vi.mock('../../../../api/whatif', async (importOriginal) => {
  const actual = await importOriginal<typeof import('../../../../api/whatif')>();
  return { ...actual, optimizeInputs: vi.fn() };
});

import { OptimisePanel } from '../OptimisePanel';
import { optimizeInputs, type FeatureInfo, type OptimizeResponse } from '../../../../api/whatif';
import { resetScenarioSessions } from '../../../../store/scenarioSessionStore';

const features: FeatureInfo[] = [
  { name: 'brent', type: 'numeric', min: 30.8, max: 131.22, mean: 75, available: true },
  { name: 'dubai', type: 'numeric', min: 28, max: 131.22, mean: 74, available: true },
  { name: 'wti', type: 'numeric', min: 20, max: 120, mean: 65, available: true },
];
const baseline = { brent: 75.12, dubai: 74.3, wti: 64.5 };

const RESPONSE: OptimizeResponse = {
  best_inputs: { brent: 30.8, dubai: 131.22 },
  predicted: 1423.28,
  baseline_predicted: 521.616,
  improvement: 901.667,
  history: [
    { eval: 0, predicted: 521.616 },
    { eval: 1, predicted: 1423.28 },
  ],
  n_evals: 2,
  converged: true,
  method: 'linprog',
  warnings: [],
  sign_check: [],
  model_id: 'lm',
};

function renderPanel(extra: Partial<React.ComponentProps<typeof OptimisePanel>> = {}) {
  return render(
    <OptimisePanel
      workflowId="job-1"
      modelId="lm"
      features={features}
      baselineFeatures={baseline}
      outcome="refinery_kbd"
      outcomeRange={{ min: 0, max: 666, n: 384 }}
      {...extra}
    />,
  );
}

describe('OptimisePanel answer checks', () => {
  beforeEach(() => {
    vi.mocked(optimizeInputs).mockReset();
    vi.mocked(optimizeInputs).mockResolvedValue(RESPONSE);
    resetScenarioSessions();
  });

  it('starts with no predictor ticked and asks which inputs can be changed', () => {
    renderPanel();
    expect(screen.getByText('Which inputs can you change?')).toBeInTheDocument();
    for (const name of ['brent', 'dubai', 'wti']) {
      expect(screen.getByLabelText(`Include ${name}`)).not.toBeChecked();
    }
    // The training range is still offered as the starting bounds.
    expect(screen.getByLabelText('brent low')).toHaveValue('30.8');
    expect(screen.getByTestId('optimise-run')).toBeDisabled();
    expect(screen.getByTestId('optimise-which-inputs')).toHaveTextContent(
      'Tick at least one input to run the search.',
    );
  });

  it('searches only the inputs the analyst ticked', async () => {
    renderPanel();
    fireEvent.click(screen.getByLabelText('Include brent'));
    fireEvent.click(screen.getByTestId('optimise-run'));
    await waitFor(() => expect(optimizeInputs).toHaveBeenCalledTimes(1));
    expect(vi.mocked(optimizeInputs).mock.calls[0][0].decision_vars).toEqual({
      brent: { low: 30.8, high: 131.22 },
    });
  });

  it('warns with the numbers when the prediction is outside every observed outcome', async () => {
    renderPanel();
    fireEvent.click(screen.getByLabelText('Include brent'));
    fireEvent.click(screen.getByLabelText('Include dubai'));
    fireEvent.click(screen.getByTestId('optimise-run'));
    const warning = await screen.findByTestId('optimise-range-warning');
    expect(warning).toHaveAttribute('role', 'alert');
    expect(warning).toHaveTextContent('The predicted refinery_kbd of 1,423.28 is above the largest value');
    expect(warning).toHaveTextContent('observed refinery_kbd runs from 0.000 to 666.000');
  });

  it('warns when most of the searched inputs sit on a bound', async () => {
    renderPanel();
    fireEvent.click(screen.getByLabelText('Include brent'));
    fireEvent.click(screen.getByLabelText('Include dubai'));
    fireEvent.click(screen.getByTestId('optimise-run'));
    const warning = await screen.findByTestId('optimise-bound-warning');
    expect(warning).toHaveTextContent('2 of the 2 inputs searched ended on their Low or High bound (brent, dubai)');
  });

  it('gives neither warning for an answer inside the range and the bounds', async () => {
    vi.mocked(optimizeInputs).mockResolvedValue({
      ...RESPONSE,
      best_inputs: { brent: 60, dubai: 90 },
      predicted: 600,
    });
    renderPanel();
    fireEvent.click(screen.getByLabelText('Include brent'));
    fireEvent.click(screen.getByLabelText('Include dubai'));
    fireEvent.click(screen.getByTestId('optimise-run'));
    await screen.findByTestId('optimise-result');
    expect(screen.queryByTestId('optimise-range-warning')).not.toBeInTheDocument();
    expect(screen.queryByTestId('optimise-bound-warning')).not.toBeInTheDocument();
  });

  it('shows the change from baseline for each input and captions the sparkline', async () => {
    renderPanel();
    fireEvent.click(screen.getByLabelText('Include brent'));
    fireEvent.click(screen.getByLabelText('Include dubai'));
    fireEvent.click(screen.getByTestId('optimise-run'));
    await screen.findByTestId('optimise-result');
    expect(screen.getByRole('columnheader', { name: 'Change' })).toBeInTheDocument();
    expect(screen.getByTestId('optimise-change-brent')).toHaveTextContent('-44.320');
    expect(screen.getByTestId('optimise-change-dubai')).toHaveTextContent('+56.920');
    expect(screen.getByTestId('optimise-progress')).toHaveTextContent(
      'Search progress: predicted refinery_kbd at each of the 2 points tried, first to last.',
    );
  });

  it('labels the limit by what it constrains', () => {
    renderPanel();
    expect(screen.queryByText('Upper bound')).not.toBeInTheDocument();
    const limit = screen.getByLabelText('Constraint variable').closest('label');
    expect(limit).toHaveTextContent('Limit an input: keep');
    expect(limit).toHaveTextContent('at or below');
  });

  it('keeps the setup and the result after leaving the tab', async () => {
    const first = renderPanel();
    fireEvent.click(screen.getByLabelText('Include brent'));
    fireEvent.change(screen.getByLabelText('brent high'), { target: { value: '90' } });
    fireEvent.click(screen.getByTestId('optimise-run'));
    await screen.findByTestId('optimise-result');

    first.unmount();
    renderPanel();

    expect(screen.getByLabelText('Include brent')).toBeChecked();
    expect(screen.getByLabelText('brent high')).toHaveValue('90');
    expect(screen.getByTestId('optimise-result')).toHaveTextContent('1,423.28');
    expect(optimizeInputs).toHaveBeenCalledTimes(1);
  });

  it('does not carry one model\'s setup over to another model', async () => {
    const first = renderPanel();
    fireEvent.click(screen.getByLabelText('Include brent'));
    fireEvent.click(screen.getByTestId('optimise-run'));
    await screen.findByTestId('optimise-result');

    first.unmount();
    renderPanel({ modelId: 'tree' });

    expect(screen.getByLabelText('Include brent')).not.toBeChecked();
    expect(screen.queryByTestId('optimise-result')).not.toBeInTheDocument();
  });
});
