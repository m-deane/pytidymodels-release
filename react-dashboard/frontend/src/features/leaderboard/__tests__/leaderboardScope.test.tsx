/**
 * The leaderboard embedded in Compare lists the rows the Compare filters leave
 * in view (passed as `scopeKeys`), says so, and keeps its header in the flow
 * of the card instead of sticking over the table.
 */
import { afterEach, describe, expect, it, vi } from 'vitest';
import { render, screen } from '@testing-library/react';
import '@testing-library/jest-dom';
import { ModelLeaderboard } from '../ModelLeaderboard';
import { leaderboardScopeKey } from '../leaderboardTypes';
import type { ModelStats, WorkflowResult } from '../../../types/modelResults';

vi.mock('../../../services/apiClient', () => ({
  apiClient: {
    getLeaderboard: vi.fn().mockResolvedValue({ rows: [] }),
  },
}));

let activeResult: Partial<WorkflowResult> | null = null;

vi.mock('../../../store/resultsStore', async () => {
  const actual = await vi.importActual<typeof import('../../../store/resultsStore')>(
    '../../../store/resultsStore'
  );
  return {
    ...actual,
    useResultsStore: () => ({ getActiveResult: () => activeResult }),
  };
});

function stat(model: string, group: string, test_rmse: number): ModelStats {
  return {
    model_id: `formula_1_${model} | ${model}`,
    model,
    wflow_id: `formula_1_${model}`,
    group,
    test_rmse,
    test_mae: test_rmse * 0.8,
    test_rsq: 0.5,
  };
}

const STATS: ModelStats[] = [
  stat('linear_reg', 'Algeria', 300),
  stat('rand_forest', 'Algeria', 320),
  stat('linear_reg', 'Denmark', 14),
  stat('rand_forest', 'Denmark', 13),
];

function result(): Partial<WorkflowResult> {
  // Not server-backed (no jobId): no scoring calls, rows come from modelStats.
  return {
    id: 'nested-run',
    outputs: [],
    stats: [],
    coefficients: [],
    modelStats: STATS,
    filterOptions: {
      workflows: [], groups: ['Algeria', 'Denmark'], models: [], modelTypes: [], modelGroups: [], splits: [],
    },
  };
}

afterEach(() => {
  activeResult = null;
});

describe('ModelLeaderboard scoped by the host tab', () => {
  it('lists only the scoped rows and says the filters above apply', async () => {
    activeResult = result();
    const denmarkOnly = new Set(STATS.filter((s) => s.group === 'Denmark').map(leaderboardScopeKey));
    render(<ModelLeaderboard embedded scopeKeys={denmarkOnly} />);

    expect(await screen.findByText('2 models')).toBeInTheDocument();
    expect(screen.getByTestId('leaderboard-scope-note')).toHaveTextContent(
      'Lists 2 of 4 model rows: the filters, metric slicers and constraints above apply here too.',
    );
    const cards = screen.getByRole('list', { name: 'Model ranks' });
    expect(cards).toHaveTextContent('Denmark');
    expect(cards).not.toHaveTextContent('Algeria');
  });

  it('shows every row and no note when nothing is filtered out', async () => {
    activeResult = result();
    render(<ModelLeaderboard embedded scopeKeys={new Set(STATS.map(leaderboardScopeKey))} />);
    expect(await screen.findByText('4 models')).toBeInTheDocument();
    expect(screen.queryByTestId('leaderboard-scope-note')).not.toBeInTheDocument();
  });

  it('pins the embedded header below the shell header from sm up, on an opaque background', async () => {
    activeResult = result();
    render(<ModelLeaderboard embedded />);
    const heading = await screen.findByText('Model Leaderboard');
    const header = heading.closest('.card-header-aurora') as HTMLElement;
    expect(header).not.toBeNull();
    // Sticky at the shell header's height (0px inside the hub's scrollport).
    expect(header.className).toContain('sm:!sticky');
    expect(header.className).toContain('sm:top-[var(--chrome-header)]');
    expect(header.className).toContain('!bg-[var(--bg-secondary)]');
    // The selects take a fixed width from sm up, so the pinned header is one row.
    for (const label of ['Primary ranking metric', 'Filter by group']) {
      expect(screen.getByLabelText(label).closest('.sm\\:w-40')).not.toBeNull();
    }
  });
});
