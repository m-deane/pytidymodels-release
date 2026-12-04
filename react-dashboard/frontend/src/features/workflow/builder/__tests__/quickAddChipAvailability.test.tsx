import { describe, it, expect, beforeEach, vi } from 'vitest';
import { render, screen } from '@testing-library/react';
import '@testing-library/jest-dom';

const fetchApi = vi.fn();
vi.mock('../../../../api/client', async (orig) => {
  const actual = await orig<typeof import('../../../../api/client')>();
  return { ...actual, fetchApi: (...args: unknown[]) => fetchApi(...args) };
});

import { ModelHeadline } from '../SectionHeadlines';
import { useWorkflowStore } from '../../../../store/workflowStore';

// The gallery marks models whose packages are missing; the one-tap chips must
// carry the same note so the short path does not hide it.
describe('quick-add chip availability note', () => {
  beforeEach(() => {
    fetchApi.mockReset();
    useWorkflowStore.setState({ models: [] });
  });

  it('shows "needs xgboost" on the Boosted Trees chip when the engine is missing', async () => {
    fetchApi.mockResolvedValue({
      rand_forest: { available: true, missing_packages: [] },
      boost_tree: { available: false, missing_packages: ['xgboost'] },
    });
    render(<ModelHeadline onAddModel={() => {}} />);
    const chip = screen.getByRole('button', { name: 'Quick add Boosted Trees' });
    expect(await screen.findByText('needs xgboost')).toBeInTheDocument();
    expect(chip).toHaveAccessibleDescription('needs xgboost');
    expect(screen.getByRole('button', { name: 'Quick add Random Forest' })).not.toHaveAccessibleDescription();
  });

  it('shows no note when the availability request fails', async () => {
    fetchApi.mockRejectedValue(new Error('offline'));
    render(<ModelHeadline onAddModel={() => {}} />);
    await Promise.resolve();
    expect(screen.queryByText(/^needs /)).toBeNull();
  });
});
