import { describe, it, expect, vi, beforeEach } from 'vitest';
import { render, screen, waitFor } from '@testing-library/react';
import '@testing-library/jest-dom';

vi.mock('../../../api/whatif', async (importOriginal) => {
  const actual = await importOriginal<typeof import('../../../api/whatif')>();
  return {
    ...actual,
    getFeatureMetadata: vi.fn(),
    whatIfProfiler: vi.fn(),
  };
});

import { CompareProfiler } from '../CompareProfiler';
import { getFeatureMetadata, whatIfProfiler } from '../../../api/whatif';

const models = [
  { id: 'linear', label: 'Linear' },
  { id: 'forest', label: 'Forest' },
];

describe('CompareProfiler', () => {
  beforeEach(() => {
    vi.mocked(getFeatureMetadata).mockReset();
    vi.mocked(whatIfProfiler).mockReset();
    vi.mocked(getFeatureMetadata).mockResolvedValue({
      features: [{ name: 'x1', type: 'numeric', min: 0, max: 1, mean: 0.5 }],
      outcome: 'y',
      date_column: null,
      model_id: 'linear',
    });
    vi.mocked(whatIfProfiler).mockResolvedValue({
      feature: 'x1',
      curves: [
        { model_id: 'linear', values: [0, 0.5, 1], predictions: [1, 2, 3] },
        { model_id: 'forest', values: [0, 0.5, 1], predictions: [4, 4, 4] },
      ],
    });
  });

  it('renders each model prediction from the profiler response', async () => {
    render(<CompareProfiler workflowId="job-1" models={models} />);
    await waitFor(() => expect(whatIfProfiler).toHaveBeenCalled());
    const request = vi.mocked(whatIfProfiler).mock.calls[0][0];
    expect(request.model_ids).toEqual(['linear', 'forest']);
    expect(request.vary_feature).toBe('x1');
    expect(request.vary_min).toBe(0);
    expect(request.vary_max).toBe(1);

    const readings = await screen.findAllByTestId('profiler-reading');
    expect(readings.map((node) => node.getAttribute('data-prediction'))).toEqual(['2', '4']);
    expect(screen.getByTestId('profiler-x')).toHaveTextContent('0.5');
  });
});
