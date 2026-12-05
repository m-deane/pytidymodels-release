/**
 * A run fitted once per group (nested) has no pooled model, so What-If and
 * Optimise must not offer "All groups (pooled)" for it, and must start on a
 * group. A global run has groups too and keeps the pooled choice: the run's
 * recorded fit mode decides, never the group count.
 */
import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest';
import { render, screen, cleanup, waitFor } from '@testing-library/react';
import '@testing-library/jest-dom';

const runMode = vi.hoisted(() => vi.fn());
vi.mock('../../../../api/diagnostics', () => ({ getEnsembleRunMode: runMode }));

const activeResult = {
  jobId: 'job-nested',
  stats: [
    { wflow_id: 'recipe_1_rand_forest', model: 'rand_forest', group: 'Algeria' },
    { wflow_id: 'recipe_1_rand_forest', model: 'rand_forest', group: 'Germany' },
  ],
};
vi.mock('../../../../store/resultsStore', () => ({
  useResultsStore: () => ({
    getActiveResult: () => activeResult,
    getRankedModels: () => [{ wflow_id: 'recipe_1_rand_forest', model: 'rand_forest' }],
  }),
}));

import { useScoringContext } from '../useScoringContext';
import { ScoringContextPickers } from '../ScoringContextPickers';
import { useScenarioSessionStore } from '../../../../store/scenarioSessionStore';
import { useDashboardFilterStore } from '../../../../store/dashboardFilterStore';

function Harness() {
  const context = useScoringContext('whatif');
  return (
    <>
      <ScoringContextPickers
        context={context}
        resolvedModelId={null}
        modelAriaLabel="Model"
        groupAriaLabel="Group"
      />
      <span data-testid="selected-group">{context.selectedGroup}</span>
    </>
  );
}

function groupOptions(): string[] {
  const select = screen.getByRole('combobox', { name: 'Group' }) as HTMLSelectElement;
  return Array.from(select.options).map((o) => o.textContent ?? '');
}

beforeEach(() => {
  runMode.mockReset();
  useScenarioSessionStore.setState({ selection: {} });
  useDashboardFilterStore.setState({ groupFilter: [] });
});
afterEach(cleanup);

describe('useScoringContext on a run fitted per group', () => {
  it('offers no pooled choice and starts on the first group', async () => {
    runMode.mockResolvedValue({ fit_mode: 'nested', per_group_fits: true });
    render(<Harness />);
    await waitFor(() => expect(screen.getByTestId('selected-group')).toHaveTextContent('Algeria'));
    expect(groupOptions()).toEqual(['Algeria', 'Germany']);
    expect(screen.queryByText('All groups (pooled)')).not.toBeInTheDocument();
    expect(runMode).toHaveBeenCalledWith('job-nested');
  });

  it('keeps the pooled choice for a global run', async () => {
    runMode.mockResolvedValue({ fit_mode: 'global', per_group_fits: false });
    render(<Harness />);
    await waitFor(() => expect(runMode).toHaveBeenCalled());
    expect(groupOptions()).toEqual(['All groups (pooled)', 'Algeria', 'Germany']);
    expect(screen.getByTestId('selected-group')).toHaveTextContent('');
  });
});
