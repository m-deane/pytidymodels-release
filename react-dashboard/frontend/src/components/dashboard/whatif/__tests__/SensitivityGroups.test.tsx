/**
 * What-If grouped permutation importance.
 *
 * A named group is stored, sent with the PFI request, and rendered as a
 * distinct group row.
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
import { whatIfSensitivity, type FeatureInfo, type SensitivityResponse } from '../../../../api/whatif';
import { useWorkflowStore } from '../../../../store/workflowStore';

const features: FeatureInfo[] = [
  { name: 'price', type: 'numeric', min: 0, max: 10, mean: 5 },
  { name: 'price_lag1', type: 'numeric', min: 0, max: 10, mean: 5 },
  { name: 'other', type: 'numeric', min: 0, max: 1, mean: 0 },
];

const RESPONSE: SensitivityResponse = {
  feature: '',
  values: [],
  predictions: [],
  pred_lower: null,
  pred_upper: null,
  model_id: 'linear_reg_sklearn',
  method: 'pfi',
  kind: 'scores',
  scores: [
    { feature: 'price', importance: 1.2, rank: 1, is_group: true },
    { feature: 'other', importance: 0.1, rank: 2, is_group: false },
  ],
};

describe('SensitivityPanel grouped PFI', () => {
  beforeEach(() => {
    vi.mocked(whatIfSensitivity).mockReset();
    useWorkflowStore.setState({ importanceGroups: [] });
  });

  it('persists a group, sends it, and marks the group row', async () => {
    vi.mocked(whatIfSensitivity).mockResolvedValue(RESPONSE);

    render(
      <SensitivityPanel
        workflowId="job-1"
        features={features}
        baselineFeatures={{}}
        outcome="y"
      />,
    );

    fireEvent.change(screen.getByRole('combobox', { name: /select sensitivity method/i }), {
      target: { value: 'pfi' },
    });
    fireEvent.change(screen.getByRole('textbox', { name: /importance group name/i }), {
      target: { value: 'price' },
    });
    fireEvent.click(screen.getByRole('checkbox', { name: /include price in group/i }));
    fireEvent.click(screen.getByRole('checkbox', { name: /include price_lag1 in group/i }));
    fireEvent.click(screen.getByRole('button', { name: /add importance group/i }));

    expect(useWorkflowStore.getState().importanceGroups).toEqual([
      { name: 'price', members: ['price', 'price_lag1'] },
    ]);

    fireEvent.click(screen.getByRole('button', { name: /run sensitivity/i }));
    await waitFor(() => expect(whatIfSensitivity).toHaveBeenCalled());
    expect(vi.mocked(whatIfSensitivity).mock.calls[0][0].groups).toEqual({
      price: ['price', 'price_lag1'],
    });

    const groupRow = await screen.findByRole('row', { name: /price/i });
    expect(groupRow).toHaveAttribute('data-kind', 'group');
    expect(groupRow).toHaveTextContent('group');
  });
});
