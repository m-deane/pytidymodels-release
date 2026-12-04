/**
 * RecommendPanel — the Library's "Recommend steps" affordance.
 *
 * Pins the UI behaviour of the inline tiered-suggestions panel:
 *  1. The trigger is DISABLED (with an explanatory tooltip) until BOTH a dataset
 *     and an outcome are available, and no request fires while disabled.
 *  2. When enabled, clicking the trigger fetches and renders the three tiers
 *     (essential / recommended / optional), each row showing the step's catalog
 *     label + the engine's reason verbatim. Empty tiers are not rendered.
 *  3. Clicking a row's "Add" button calls `onInsert(step.type)` — the exact prop
 *     the Library threads to addStepAtStage.
 *  4. An unknown (not-in-catalog) step renders its raw id and a disabled Add.
 *  5. The error state shows a message + a Retry that re-fires the fetch.
 *  6. A fully-empty successful response shows the no-suggestions empty state.
 *
 * The api/recipes module is mocked so no network is touched and the response is
 * deterministic.
 */
import { describe, it, expect, beforeEach, afterEach, vi } from 'vitest';
import { render, screen, fireEvent, cleanup, waitFor } from '@testing-library/react';
import '@testing-library/jest-dom';

import { RecommendPanel } from '../RecommendPanel';
import { getStepDefinition } from '../../../../data/recipeSteps';
import { ApiError } from '../../../../api/client';
import * as recipesApi from '../../../../api/recipes';
import type { RecipeRecommendationsResponse } from '../../../../api/recipes';

vi.mock('../../../../api/recipes', async () => {
  const actual = await vi.importActual<typeof import('../../../../api/recipes')>(
    '../../../../api/recipes',
  );
  return { ...actual, recommendRecipeSteps: vi.fn() };
});

const recommendMock = vi.mocked(recipesApi.recommendRecipeSteps);

const SAMPLE: RecipeRecommendationsResponse = {
  essential: [
    { step: 'step_impute_median', reason: 'Some numeric columns contain NaNs.', params: null, columns: null },
  ],
  recommended: [
    { step: 'step_lag', reason: 'A date column was detected.', params: { lags: [1, 7, 14] }, columns: null },
  ],
  optional: [
    { step: 'step_vif', reason: 'Inference intent with many predictors.', params: null, columns: null },
  ],
};

beforeEach(() => {
  recommendMock.mockReset();
});

afterEach(() => {
  cleanup();
});

describe('RecommendPanel — gating', () => {
  it('disables the trigger when no dataset is selected, and never fetches', () => {
    const onInsert = vi.fn();
    render(<RecommendPanel onInsert={onInsert} datasetId={null} outcome={null} />);

    const trigger = screen.getByRole('button', { name: /recommend steps/i });
    expect(trigger).toBeDisabled();
    expect(trigger).toHaveAttribute('title', expect.stringMatching(/dataset/i));

    fireEvent.click(trigger);
    expect(recommendMock).not.toHaveBeenCalled();
  });

  it('disables the trigger when a dataset is loaded but no outcome is assigned', () => {
    render(<RecommendPanel onInsert={vi.fn()} datasetId="file-1" outcome={null} />);

    const trigger = screen.getByRole('button', { name: /recommend steps/i });
    expect(trigger).toBeDisabled();
    expect(trigger).toHaveAttribute('title', expect.stringMatching(/outcome/i));
  });

  it('enables the trigger once both dataset and outcome are present', () => {
    render(<RecommendPanel onInsert={vi.fn()} datasetId="file-1" outcome="sales" />);
    expect(screen.getByRole('button', { name: /recommend steps/i })).toBeEnabled();
  });
});

describe('RecommendPanel — tiered results', () => {
  it('fetches on open and renders all three tiers with labels + reasons', async () => {
    recommendMock.mockResolvedValueOnce(SAMPLE);
    render(<RecommendPanel onInsert={vi.fn()} datasetId="file-1" outcome="sales" modelType="linear_reg" />);

    fireEvent.click(screen.getByRole('button', { name: /recommend steps/i }));

    // Called with the store-derived args (intent defaults to 'prediction').
    await waitFor(() => expect(recommendMock).toHaveBeenCalledTimes(1));
    expect(recommendMock).toHaveBeenCalledWith({
      datasetId: 'file-1',
      outcome: 'sales',
      modelType: 'linear_reg',
      intent: 'prediction',
    });

    // Tier headers.
    await screen.findByText('Essential');
    expect(screen.getByText('Recommended')).toBeInTheDocument();
    expect(screen.getByText('Optional')).toBeInTheDocument();

    // The step LABEL (from the catalog) + the reason verbatim are both shown.
    const imputeLabel = getStepDefinition('step_impute_median')!.name;
    expect(screen.getByText(imputeLabel)).toBeInTheDocument();
    expect(screen.getByText('Some numeric columns contain NaNs.')).toBeInTheDocument();
    expect(screen.getByText('A date column was detected.')).toBeInTheDocument();
  });

  it('clicking a row Add button calls onInsert with the step type and mapped engine overrides', async () => {
    recommendMock.mockResolvedValueOnce(SAMPLE);
    const onInsert = vi.fn();
    render(<RecommendPanel onInsert={onInsert} datasetId="file-1" outcome="sales" />);

    fireEvent.click(screen.getByRole('button', { name: /recommend steps/i }));

    const lagLabel = getStepDefinition('step_lag')!.name;
    const addLag = await screen.findByRole('button', {
      name: new RegExp(`add ${lagLabel} step`, 'i'),
    });
    fireEvent.click(addLag);

    // The engine's suggested lags [1,7,14] are mapped to the library's comma-joined string param.
    expect(onInsert).toHaveBeenCalledWith('step_lag', { params: { lags: '1,7,14' } });
  });

  it('hides a tier whose list is empty', async () => {
    recommendMock.mockResolvedValueOnce({
      essential: [{ step: 'step_impute_median', reason: 'NaNs', params: null, columns: null }],
      recommended: [],
      optional: [],
    });
    render(<RecommendPanel onInsert={vi.fn()} datasetId="file-1" outcome="sales" />);

    fireEvent.click(screen.getByRole('button', { name: /recommend steps/i }));

    await screen.findByText('Essential');
    expect(screen.queryByText('Recommended')).not.toBeInTheDocument();
    expect(screen.queryByText('Optional')).not.toBeInTheDocument();
  });

  it('renders an unknown step as its raw id with a disabled Add', async () => {
    recommendMock.mockResolvedValueOnce({
      essential: [{ step: 'step_not_in_catalog', reason: 'engine emitted a future step', params: null, columns: null }],
      recommended: [],
      optional: [],
    });
    const onInsert = vi.fn();
    render(<RecommendPanel onInsert={onInsert} datasetId="file-1" outcome="sales" />);

    fireEvent.click(screen.getByRole('button', { name: /recommend steps/i }));

    // Raw id shown (catalog lookup missed).
    expect(await screen.findByText('step_not_in_catalog')).toBeInTheDocument();
    // Its Add button is disabled and clicking it does nothing.
    const addBtn = screen.getByRole('button', {
      name: /step_not_in_catalog .*not available in the step catalog/i,
    });
    expect(addBtn).toBeDisabled();
    fireEvent.click(addBtn);
    expect(onInsert).not.toHaveBeenCalled();
  });
});

describe('RecommendPanel — invalidates stale results on context change', () => {
  it('refetches when the outcome changes while the panel is open, replacing stale results', async () => {
    const SAMPLE_B: RecipeRecommendationsResponse = {
      essential: [{ step: 'step_dummy', reason: 'Categorical columns present.', params: null, columns: null }],
      recommended: [],
      optional: [],
    };
    recommendMock.mockResolvedValueOnce(SAMPLE).mockResolvedValueOnce(SAMPLE_B);
    const { rerender } = render(
      <RecommendPanel onInsert={vi.fn()} datasetId="file-1" outcome="sales" />,
    );

    fireEvent.click(screen.getByRole('button', { name: /recommend steps/i }));
    await screen.findByText('Essential');
    expect(recommendMock).toHaveBeenCalledTimes(1);
    expect(screen.getByText('Some numeric columns contain NaNs.')).toBeInTheDocument();

    // Outcome reassigned (e.g. user picks a different target column) while
    // the panel is still open -- must refetch, not keep showing `sales`'s
    // stale recommendations.
    rerender(<RecommendPanel onInsert={vi.fn()} datasetId="file-1" outcome="revenue" />);

    await waitFor(() => expect(recommendMock).toHaveBeenCalledTimes(2));
    expect(recommendMock).toHaveBeenLastCalledWith({
      datasetId: 'file-1',
      outcome: 'revenue',
      modelType: null,
      intent: 'prediction',
    });
    await waitFor(() =>
      expect(screen.queryByText('Some numeric columns contain NaNs.')).not.toBeInTheDocument(),
    );
    expect(await screen.findByText('Categorical columns present.')).toBeInTheDocument();
  });

  it('does not refetch on mount, only on an actual dataset/outcome/model change', () => {
    const { rerender } = render(
      <RecommendPanel onInsert={vi.fn()} datasetId="file-1" outcome="sales" />,
    );
    expect(recommendMock).not.toHaveBeenCalled();

    // Re-rendering with the SAME props (e.g. a parent re-render) must not
    // trigger a fetch either -- the panel is still closed and idle.
    rerender(<RecommendPanel onInsert={vi.fn()} datasetId="file-1" outcome="sales" />);
    expect(recommendMock).not.toHaveBeenCalled();
  });

  it('resets to idle when the dataset changes while closed, so the next open fetches fresh', async () => {
    recommendMock.mockResolvedValueOnce(SAMPLE);
    const { rerender } = render(
      <RecommendPanel onInsert={vi.fn()} datasetId="file-1" outcome="sales" />,
    );

    fireEvent.click(screen.getByRole('button', { name: /recommend steps/i }));
    await screen.findByText('Essential');
    expect(recommendMock).toHaveBeenCalledTimes(1);

    // Close the panel, then switch datasets.
    fireEvent.click(screen.getByRole('button', { name: /recommend steps/i }));
    rerender(<RecommendPanel onInsert={vi.fn()} datasetId="file-2" outcome="sales" />);

    recommendMock.mockResolvedValueOnce({
      essential: [],
      recommended: [{ step: 'step_lag', reason: 'new dataset reason', params: null, columns: null }],
      optional: [],
    });
    fireEvent.click(screen.getByRole('button', { name: /recommend steps/i }));

    await waitFor(() => expect(recommendMock).toHaveBeenCalledTimes(2));
    expect(recommendMock).toHaveBeenLastCalledWith({
      datasetId: 'file-2',
      outcome: 'sales',
      modelType: null,
      intent: 'prediction',
    });
  });
});

describe('RecommendPanel — error + empty states', () => {
  it('shows an error message and a working Retry', async () => {
    recommendMock
      .mockRejectedValueOnce(new ApiError(500, 'boom'))
      .mockResolvedValueOnce(SAMPLE);
    render(<RecommendPanel onInsert={vi.fn()} datasetId="file-1" outcome="sales" />);

    fireEvent.click(screen.getByRole('button', { name: /recommend steps/i }));

    // The ApiError message surfaces verbatim.
    await screen.findByText('boom');

    fireEvent.click(screen.getByRole('button', { name: /retry/i }));

    // Retry re-fires the fetch and the tiers now render.
    await screen.findByText('Essential');
    expect(recommendMock).toHaveBeenCalledTimes(2);
  });

  it('shows the empty state when all tiers come back empty', async () => {
    recommendMock.mockResolvedValueOnce({ essential: [], recommended: [], optional: [] });
    render(<RecommendPanel onInsert={vi.fn()} datasetId="file-1" outcome="sales" />);

    fireEvent.click(screen.getByRole('button', { name: /recommend steps/i }));

    expect(await screen.findByText(/no suggestions for this dataset/i)).toBeInTheDocument();
  });
});

describe('RecommendPanel — opened from outside (openRequest)', () => {
  // No response is made up here: the request is refused, and the tests assert
  // that it was sent once and that the panel opened.
  beforeEach(() => {
    recommendMock.mockRejectedValue(new ApiError(503, 'no backend in this test'));
  });

  it('a request present at mount opens the panel and fetches once', async () => {
    render(<RecommendPanel onInsert={vi.fn()} datasetId="file-1" outcome="sales" openRequest={1} />);
    const trigger = screen.getByRole('button', { name: /recommend steps/i });
    await waitFor(() => expect(trigger).toHaveAttribute('aria-expanded', 'true'));
    await screen.findByText('no backend in this test');
    expect(recommendMock).toHaveBeenCalledTimes(1);
    expect(recommendMock).toHaveBeenCalledWith(
      expect.objectContaining({ datasetId: 'file-1', outcome: 'sales' }),
    );
  });

  it('a new request value opens a closed panel; the same value again does nothing', async () => {
    const props = { onInsert: vi.fn(), datasetId: 'file-1', outcome: 'sales' };
    const { rerender } = render(<RecommendPanel {...props} openRequest={0} />);
    const trigger = screen.getByRole('button', { name: /recommend steps/i });
    expect(trigger).toHaveAttribute('aria-expanded', 'false');
    expect(recommendMock).not.toHaveBeenCalled();

    rerender(<RecommendPanel {...props} openRequest={1} />);
    await waitFor(() => expect(trigger).toHaveAttribute('aria-expanded', 'true'));
    await waitFor(() => expect(recommendMock).toHaveBeenCalledTimes(1));

    // The user closes it; a re-render with the same request leaves it closed.
    fireEvent.click(trigger);
    expect(trigger).toHaveAttribute('aria-expanded', 'false');
    rerender(<RecommendPanel {...props} openRequest={1} />);
    expect(trigger).toHaveAttribute('aria-expanded', 'false');
    expect(recommendMock).toHaveBeenCalledTimes(1);

    rerender(<RecommendPanel {...props} openRequest={2} />);
    await waitFor(() => expect(trigger).toHaveAttribute('aria-expanded', 'true'));
    await waitFor(() => expect(recommendMock).toHaveBeenCalledTimes(2));
  });

  it('opens without fetching when no outcome is assigned', async () => {
    render(<RecommendPanel onInsert={vi.fn()} datasetId="file-1" outcome={null} openRequest={1} />);
    const trigger = screen.getByRole('button', { name: /recommend steps/i });
    await waitFor(() => expect(trigger).toHaveAttribute('aria-expanded', 'true'));
    expect(recommendMock).not.toHaveBeenCalled();
  });
});
