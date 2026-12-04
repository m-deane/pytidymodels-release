/**
 * ST1 acceptance — RecommendedStepsRail renders the engine's tiered, verbatim
 * recommendations and adds a step via the parent's EXISTING add-step path.
 *
 * Asserts:
 *  1. Loading → tiered list (Essential/Recommended/Optional) with each engine
 *     `reason` rendered VERBATIM.
 *  2. One-click Add maps the engine `step` name → its catalog StepDefinition and
 *     fires `onAddStep` with that definition + the raw recommendation (the
 *     parent then reuses the store setter — no second write path in this unit).
 *  3. Depth 1 (Brief/Guided) renders the compact "Suggested" chip row only.
 *  4. Empty state (no tiers) and error state both degrade gracefully.
 *  5. Leak-safety glyph is computed from the REAL catalog field, not the
 *     heuristic — `step_lag` (all_numeric_predictors) reads "Leak-safe".
 *
 * The api module is mocked so no fetch happens.
 */
import { describe, it, expect, beforeEach, vi } from 'vitest';
import { render, screen, fireEvent, cleanup, waitFor } from '@testing-library/react';
import '@testing-library/jest-dom';

import { RecommendedStepsRail } from '../RecommendedStepsRail';
import { recommendRecipeSteps, type RecipeRecommendationsResponse } from '../../../api/recipes';
import { getStepDefinition } from '../../../data/recipeSteps';

// Mock the api client method (mocked fetch — no network).
vi.mock('../../../api/recipes', () => ({
  recommendRecipeSteps: vi.fn(),
}));

const mockedRecommend = vi.mocked(recommendRecipeSteps);

const FULL_RESPONSE: RecipeRecommendationsResponse = {
  essential: [
    { step: 'step_lag', reason: 'Daily data with weekly seasonality — lag features capture autocorrelation.', params: { lags: [1, 7] }, columns: 'all_numeric' },
  ],
  recommended: [
    { step: 'step_normalize', reason: 'Wide-range predictors benefit from scaling for linear models.', params: null, columns: null },
  ],
  optional: [
    { step: 'step_naomit', reason: 'Drop rows with NaN introduced by lagging before fitting.', params: null, columns: null },
  ],
};

beforeEach(() => {
  cleanup();
  mockedRecommend.mockReset();
});

describe('RecommendedStepsRail (ST1)', () => {
  it('renders the three tiers with each reason verbatim', async () => {
    mockedRecommend.mockResolvedValue(FULL_RESPONSE);
    render(
      <RecommendedStepsRail datasetId="ds1" outcome="sales" depth={2} onAddStep={vi.fn()} />
    );

    // Tier eyebrows.
    expect(await screen.findByText('Essential')).toBeInTheDocument();
    expect(screen.getByText('Recommended')).toBeInTheDocument();
    expect(screen.getByText('Optional')).toBeInTheDocument();

    // Reasons rendered VERBATIM (Trap mitigation — never paraphrased / "best").
    expect(
      screen.getByText('Daily data with weekly seasonality — lag features capture autocorrelation.')
    ).toBeInTheDocument();
    expect(
      screen.getByText('Wide-range predictors benefit from scaling for linear models.')
    ).toBeInTheDocument();
    expect(screen.queryByText(/best/i)).not.toBeInTheDocument();
  });

  it('one-click Add fires onAddStep with the resolved StepDefinition + raw rec', async () => {
    mockedRecommend.mockResolvedValue(FULL_RESPONSE);
    const onAddStep = vi.fn();
    render(
      <RecommendedStepsRail datasetId="ds1" outcome="sales" depth={2} onAddStep={onAddStep} />
    );

    const addBtn = await screen.findByRole('button', { name: /Add Lag Features/ });
    fireEvent.click(addBtn);

    expect(onAddStep).toHaveBeenCalledTimes(1);
    const [def, rec] = onAddStep.mock.calls[0];
    expect(def).toBe(getStepDefinition('step_lag'));
    expect(rec.step).toBe('step_lag');
    expect(rec.params).toEqual({ lags: [1, 7] });
  });

  it('depth 1 (Brief/Guided) renders the compact Suggested chip row only', async () => {
    mockedRecommend.mockResolvedValue(FULL_RESPONSE);
    render(
      <RecommendedStepsRail datasetId="ds1" outcome="sales" depth={1} onAddStep={vi.fn()} />
    );

    // Compact: a single "Suggested" eyebrow + chip; NOT the full tier eyebrows.
    expect(await screen.findByText('Suggested')).toBeInTheDocument();
    expect(screen.queryByText('Recommended')).not.toBeInTheDocument();
    expect(screen.queryByText('Optional')).not.toBeInTheDocument();
    // The essential pick is still addable from the chip.
    expect(screen.getByRole('button', { name: /Add Lag Features/ })).toBeInTheDocument();
  });

  it('shows the empty state when no tier has recommendations', async () => {
    mockedRecommend.mockResolvedValue({ essential: [], recommended: [], optional: [] });
    render(
      <RecommendedStepsRail datasetId="ds1" outcome="sales" depth={2} onAddStep={vi.fn()} />
    );
    expect(await screen.findByText(/No specific recommendations/i)).toBeInTheDocument();
  });

  it('shows the error state and stays usable when the call rejects', async () => {
    mockedRecommend.mockRejectedValue(new Error('backend down'));
    render(
      <RecommendedStepsRail datasetId="ds1" outcome="sales" depth={2} onAddStep={vi.fn()} />
    );
    expect(await screen.findByText(/Recommendations unavailable/i)).toBeInTheDocument();
    expect(screen.getByText(/backend down/)).toBeInTheDocument();
  });

  it('derives the leak-safety glyph from the real catalog field (step_lag → Leak-safe)', async () => {
    mockedRecommend.mockResolvedValue({
      essential: [{ step: 'step_lag', reason: 'lag it', params: null, columns: null }],
      recommended: [],
      optional: [],
    });
    render(
      <RecommendedStepsRail datasetId="ds1" outcome="sales" depth={2} onAddStep={vi.fn()} />
    );
    // step_lag's catalog columnSelector is all_numeric_predictors → leak-safe.
    expect(await screen.findByText('Leak-safe')).toBeInTheDocument();
  });

  it('warns when an engine-suggested selector touches the outcome (all_numeric)', async () => {
    mockedRecommend.mockResolvedValue({
      essential: [{ step: 'step_lag', reason: 'autoregressive', params: null, columns: 'all_numeric' }],
      recommended: [],
      optional: [],
    });
    render(
      <RecommendedStepsRail datasetId="ds1" outcome="sales" depth={2} onAddStep={vi.fn()} />
    );
    // Explicit all_numeric suggestion overrides the catalog default → touches outcome.
    expect(await screen.findByText('Touches outcome')).toBeInTheDocument();
  });

  it('passes the model type through to the engine call', async () => {
    mockedRecommend.mockResolvedValue(FULL_RESPONSE);
    render(
      <RecommendedStepsRail datasetId="ds1" outcome="sales" modelType="linear_reg" depth={2} onAddStep={vi.fn()} />
    );
    await waitFor(() =>
      expect(mockedRecommend).toHaveBeenCalledWith(
        expect.objectContaining({ datasetId: 'ds1', outcome: 'sales', modelType: 'linear_reg' })
      )
    );
  });
});
