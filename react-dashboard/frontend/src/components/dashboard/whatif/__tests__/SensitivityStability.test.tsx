/**
 * Fold stability calls the resample-importance endpoint and renders the summary.
 */

import { describe, it, expect, vi, beforeEach } from 'vitest';
import { render, screen, fireEvent, waitFor } from '@testing-library/react';
import '@testing-library/jest-dom';

vi.mock('../../../../api/whatif', async (importOriginal) => {
  const actual = await importOriginal<typeof import('../../../../api/whatif')>();
  return {
    ...actual,
    whatIfSensitivity: vi.fn(),
    whatIfImportanceStability: vi.fn(),
  };
});

import { SensitivityPanel } from '../SensitivityPanel';
import {
  whatIfImportanceStability,
  type FeatureInfo,
  type ImportanceStabilityResponse,
} from '../../../../api/whatif';

const features: FeatureInfo[] = [
  { name: 'strong', type: 'numeric', min: -2, max: 2, mean: 0 },
];

const RESPONSE: ImportanceStabilityResponse = {
  method: 'pfi',
  model_id: 'linear',
  summary: [
    { variable: 'strong', mean: 1.5, sd: 0.2, cv: 0.13, mean_rank: 1, rank_sd: 0 },
    { variable: 'weak', mean: 0.2, sd: 0.05, cv: 0.25, mean_rank: 2, rank_sd: 0 },
  ],
  detail: [],
};

describe('SensitivityPanel fold stability', () => {
  beforeEach(() => {
    vi.mocked(whatIfImportanceStability).mockReset();
    vi.mocked(whatIfImportanceStability).mockResolvedValue(RESPONSE);
  });

  it('requests held-out importance and renders the variable means', async () => {
    render(
      <SensitivityPanel
        workflowId="job-1"
        modelId="linear"
        groupVal="north"
        features={features}
        baselineFeatures={{ strong: 0 }}
        outcome="y"
        disabled
      />,
    );

    const button = screen.getByRole('button', { name: /fold stability/i });
    expect(button).toBeEnabled();
    fireEvent.click(button);

    await waitFor(() => expect(whatIfImportanceStability).toHaveBeenCalled());
    expect(vi.mocked(whatIfImportanceStability).mock.calls[0][0]).toMatchObject({
      workflow_id: 'job-1',
      model_id: 'linear',
      group_val: 'north',
      method: 'pfi',
      n_repeats: 5,
      max_splits: 5,
    });
    await waitFor(() =>
      expect(screen.getByText(/importance stability across held-out windows/i)).toBeInTheDocument(),
    );
    expect(screen.getAllByText('strong').length).toBeGreaterThan(1);
    expect(screen.getByText('1.500')).toBeInTheDocument();
    expect(screen.getByText('weak')).toBeInTheDocument();
  });
});
