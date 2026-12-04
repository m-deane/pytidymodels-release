/**
 * Leaderboard phone cards show each metric once.
 *
 * The card led with the primary metric and then a hard-coded RMSE, so a board
 * ranked on Test RMSE read "Test RMSE 44.76 | RMSE 44.76 | R²" and MAE fell
 * off the face of the card.
 */
import { afterEach, describe, expect, it, vi } from 'vitest';
import { render, screen, within } from '@testing-library/react';
import '@testing-library/jest-dom';
import { rankCardFields } from '../rankCardFields';
import { ModelLeaderboard } from '../ModelLeaderboard';
import type { ModelStats, WorkflowResult } from '../../../types/modelResults';

vi.mock('../../../services/apiClient', () => ({
  apiClient: { getLeaderboard: vi.fn().mockResolvedValue({ rows: [] }) },
}));

let activeResult: Partial<WorkflowResult> | null = null;
vi.mock('../../../store/resultsStore', async () => {
  const actual = await vi.importActual<typeof import('../../../store/resultsStore')>(
    '../../../store/resultsStore',
  );
  return { ...actual, useResultsStore: () => ({ getActiveResult: () => activeResult }) };
});

afterEach(() => {
  activeResult = null;
});

const labels = (fields: Array<{ label: string }>) => fields.map((f) => f.label);

describe('rankCardFields', () => {
  it('shows the primary metric, then MAE and R², when ranked on Test RMSE', () => {
    const { headline, details } = rankCardFields('test_rmse', false);
    expect(labels(headline)).toEqual(['Test RMSE', 'MAE', 'R²']);
    expect(labels(details)).toEqual(['CV RMSE']);
  });

  it('never repeats the primary metric, whichever it is', () => {
    for (const key of ['test_rmse', 'test_mae', 'test_rsq', 'cv_rmse', 'test_mape', 'aic'] as const) {
      for (const desirability of [false, true]) {
        const { headline, details } = rankCardFields(key, desirability);
        const keys = [...headline, ...details].flatMap((f) => (f.kind === 'metric' ? [f.key] : []));
        expect(new Set(keys).size).toBe(keys.length);
        expect(keys.filter((k) => k === key)).toHaveLength(1);
        expect(headline).toHaveLength(3);
      }
    }
  });

  it('leads with desirability when custom scoring is on and keeps the primary metric in the details', () => {
    const { headline, details } = rankCardFields('test_rmse', true);
    expect(labels(headline)).toEqual(['Desirability', 'MAE', 'R²']);
    expect(labels(details)).toEqual(['CV RMSE', 'Test RMSE']);
  });

  it('keeps RMSE on the card when the board is ranked on something else', () => {
    expect(labels(rankCardFields('test_mae', false).headline)).toEqual(['Test MAE', 'RMSE', 'R²']);
    expect(labels(rankCardFields('cv_rmse', false).headline)).toEqual(['CV RMSE', 'RMSE', 'MAE']);
  });
});

describe('leaderboard phone card', () => {
  it('leads with the rank score, prints RMSE once and puts MAE on the face of the card', async () => {
    const stats: ModelStats[] = [
      {
        model_id: 'formula_1_linear_reg',
        model: 'linear_reg',
        wflow_id: 'formula_1_linear_reg',
        test_rmse: 44.76,
        test_mae: 31.25,
        test_rsq: -0.06,
        test_rmse_provenance: 'holdout',
        test_mae_provenance: 'holdout',
      },
    ];
    activeResult = {
      id: 'imported-run',
      outputs: [],
      stats: [],
      coefficients: [],
      modelStats: stats,
      filterOptions: { workflows: [], groups: [], models: [], modelTypes: [], modelGroups: [], splits: [] },
    };
    render(<ModelLeaderboard embedded />);
    const list = await screen.findByRole('list', { name: 'Model ranks' });
    const card = within(list).getAllByRole('listitem')[0];
    const face = card.querySelector('button dl') as HTMLElement;
    const terms = Array.from(face.querySelectorAll('dt')).map((dt) => dt.textContent);
    // The board opens on the shared rank score, then the usual accuracy metrics.
    expect(terms).toEqual(['Rank score', 'RMSE', 'MAE']);
    // The same value is not printed twice on the face of the card.
    const values = Array.from(face.querySelectorAll('dd')).map((dd) => dd.textContent);
    expect(new Set(values).size).toBe(3);
    // Each metric is named once on the card.
    const allTerms = Array.from(card.querySelectorAll('dt')).map((dt) => dt.textContent);
    expect(allTerms.filter((t) => t === 'RMSE')).toHaveLength(1);
    expect(allTerms.filter((t) => t === 'MAE')).toHaveLength(1);
    expect(new Set(allTerms).size).toBe(allTerms.length);
  });
});
