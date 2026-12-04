/**
 * E5: SensitivityPanel wires the previously orphaned whatIfSensitivity API.
 *
 * Locks the contract that matters:
 *  - the sweep request carries the selected group_val (nested/grouped fits), and
 *    null when no group is chosen;
 *  - the varied feature defaults to the first numeric feature;
 *  - a successful response renders a value → prediction table;
 *  - a failure surfaces an error instead of a curve.
 */

import { describe, it, expect, vi, beforeEach } from 'vitest';
import { render, screen, fireEvent, waitFor } from '@testing-library/react';
import '@testing-library/jest-dom';

vi.mock('../../../../api/whatif', async (importOriginal) => {
  const actual = await importOriginal<typeof import('../../../../api/whatif')>();
  return {
    ...actual,
    whatIfSensitivity: vi.fn(),
  };
});

import { SensitivityPanel } from '../SensitivityPanel';
import {
  whatIfSensitivity,
  type FeatureInfo,
  type SensitivityResponse,
} from '../../../../api/whatif';

const features: FeatureInfo[] = [
  { name: 'x1', type: 'numeric', min: 0, max: 10, mean: 5 },
  { name: 'cat', type: 'categorical', categories: ['a', 'b'] },
];

const RESPONSE: SensitivityResponse = {
  feature: 'x1',
  values: [0, 5, 10],
  predictions: [1, 2, 3],
  pred_lower: [0.5, 1.5, 2.5],
  pred_upper: [1.5, 2.5, 3.5],
  model_id: 'wf | linear_reg',
};

describe('SensitivityPanel (E5)', () => {
  beforeEach(() => {
    vi.mocked(whatIfSensitivity).mockReset();
  });

  it('sends group_val + the first numeric feature and renders the curve', async () => {
    vi.mocked(whatIfSensitivity).mockResolvedValue(RESPONSE);

    render(
      <SensitivityPanel
        workflowId="job-1"
        modelId="wf | linear_reg"
        groupVal="Italy"
        features={features}
        baselineFeatures={{ x1: 5, cat: 'a' }}
        outcome="sales"
      />,
    );

    fireEvent.click(screen.getByRole('button', { name: /run sensitivity/i }));

    await waitFor(() => expect(whatIfSensitivity).toHaveBeenCalledTimes(1));
    const arg = vi.mocked(whatIfSensitivity).mock.calls[0][0];
    expect(arg.group_val).toBe('Italy');
    expect(arg.vary_feature).toBe('x1');
    expect(arg.workflow_id).toBe('job-1');
    expect(arg.baseline_features).toEqual({ x1: 5, cat: 'a' });

    // The prediction curve renders as a table (2.000 is the middle prediction).
    await waitFor(() => expect(screen.getByText('2.000')).toBeInTheDocument());
  });

  it('sends group_val: null when no group is provided', async () => {
    vi.mocked(whatIfSensitivity).mockResolvedValue(RESPONSE);

    render(
      <SensitivityPanel
        workflowId="job-1"
        features={features}
        baselineFeatures={{ x1: 5 }}
        outcome="y"
      />,
    );

    fireEvent.click(screen.getByRole('button', { name: /run sensitivity/i }));
    await waitFor(() => expect(whatIfSensitivity).toHaveBeenCalled());
    expect(vi.mocked(whatIfSensitivity).mock.calls[0][0].group_val).toBeNull();
  });

  it('surfaces an error and renders no curve on failure', async () => {
    vi.mocked(whatIfSensitivity).mockRejectedValue(new Error('sweep failed'));

    render(
      <SensitivityPanel
        workflowId="job-1"
        features={features}
        baselineFeatures={{}}
        outcome="y"
      />,
    );

    fireEvent.click(screen.getByRole('button', { name: /run sensitivity/i }));
    await waitFor(() => expect(screen.getByText('sweep failed')).toBeInTheDocument());
    // No prediction table row should be present.
    expect(screen.queryByText('2.000')).not.toBeInTheDocument();
  });

  it('disables the run button for time-series models', () => {
    render(
      <SensitivityPanel
        workflowId="job-1"
        features={features}
        baselineFeatures={{}}
        outcome="y"
        disabled
      />,
    );
    expect(screen.getByRole('button', { name: /run sensitivity/i })).toBeDisabled();
  });
});
