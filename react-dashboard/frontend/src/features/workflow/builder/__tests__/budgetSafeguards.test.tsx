/**
 * BudgetSafeguards — the Execute section's always-shown block.
 *
 * Runs against the REAL store. Covers: both limits render and write with
 * tuning off; the search-budget input appears only with tuning on and a
 * parameter marked, and writes the field its method reads; the warning banners
 * follow the limits.
 */
import { afterEach, beforeEach, describe, expect, it } from 'vitest';
import '@testing-library/jest-dom';
import { cleanup, fireEvent, render, screen } from '@testing-library/react';
import { BudgetSafeguards } from '../BudgetSafeguards';
import { getModelDefinition } from '../../../../data/modelDefinitions';
import { buildModelConfig } from '../modelFactory';
import { useWorkflowStore } from '../../../../store/workflowStore';

function tunedBoostedTrees(params: string[]): void {
  const def = getModelDefinition('boost_tree');
  if (!def) throw new Error('boost_tree is missing from the model catalogue');
  const store = useWorkflowStore.getState();
  const model = buildModelConfig(def, []);
  store.setModels([model]);
  for (const name of params) store.updateModelParam(model.id, name, { tune: true });
}

const cfg = () => useWorkflowStore.getState().workflowSetConfig;
const set = (c: Parameters<ReturnType<typeof useWorkflowStore.getState>['setWorkflowSetConfig']>[0]) =>
  useWorkflowStore.getState().setWorkflowSetConfig(c);

beforeEach(() => {
  useWorkflowStore.getState().resetWorkflow();
});

afterEach(() => {
  cleanup();
});

describe('BudgetSafeguards with tuning off', () => {
  it('shows the group and both limits with their stored defaults', () => {
    render(<BudgetSafeguards />);
    expect(screen.getByText('Budget & safeguards', { selector: 'legend' })).toBeInTheDocument();
    expect(screen.getByRole('spinbutton', { name: /maximum total model fits/i })).toHaveValue(100);
    expect(screen.getByRole('spinbutton', { name: /^maximum grid size$/i })).toHaveValue(50);
    expect(screen.getByRole('switch', { name: /enforce max grid size/i })).toBeInTheDocument();
  });

  it('writes both limits to the store', () => {
    render(<BudgetSafeguards />);
    fireEvent.change(screen.getByRole('spinbutton', { name: /maximum total model fits/i }), {
      target: { value: '250' },
    });
    fireEvent.change(screen.getByRole('spinbutton', { name: /^maximum grid size$/i }), {
      target: { value: '80' },
    });
    expect(cfg().maxModelFits).toBe(250);
    expect(cfg().maxGridSize).toBe(80);
  });

  it('has no search-budget input and says why', () => {
    render(<BudgetSafeguards />);
    expect(screen.queryByTestId('budget-search-budget')).toBeNull();
    expect(screen.getByTestId('budget-no-search')).toHaveTextContent(/tuning is off/i);
  });

  it('says a parameter must be marked when tuning is on with nothing to tune', () => {
    set({ tuningMethod: 'grid' });
    render(<BudgetSafeguards />);
    expect(screen.queryByTestId('budget-search-budget')).toBeNull();
    expect(screen.getByTestId('budget-no-search')).toHaveTextContent(/no parameter is marked to tune/i);
  });

  it('treats the CV-only method as not tuning', () => {
    tunedBoostedTrees(['trees']);
    set({ tuningMethod: 'fit_resamples' });
    render(<BudgetSafeguards />);
    expect(screen.queryByTestId('budget-search-budget')).toBeNull();
  });
});

describe('BudgetSafeguards search budget', () => {
  it('grid search edits the grid levels', () => {
    tunedBoostedTrees(['trees']);
    set({ tuningMethod: 'grid', tuningGridSize: 5 });
    render(<BudgetSafeguards />);
    const input = screen.getByRole('spinbutton', { name: 'Grid levels per parameter' });
    expect(input).toHaveValue(5);
    expect(screen.getByText('5 total combinations')).toBeInTheDocument();
    fireEvent.change(input, { target: { value: '7' } });
    expect(cfg().tuningGridSize).toBe(7);
  });

  it('Bayesian search edits the iteration count and leaves the grid levels alone', () => {
    tunedBoostedTrees(['trees']);
    set({ tuningMethod: 'bayes', tuningMaxIterations: 25, tuningGridSize: 5 });
    render(<BudgetSafeguards />);
    const input = screen.getByRole('spinbutton', { name: 'Maximum tuning iterations' });
    expect(input).toHaveValue(25);
    fireEvent.change(input, { target: { value: '40' } });
    expect(cfg().tuningMaxIterations).toBe(40);
    expect(cfg().tuningGridSize).toBe(5);
  });

  it('a genetic run edits the generation count', () => {
    tunedBoostedTrees(['trees']);
    set({ tuningMethod: 'genetic', tuningMaxIterations: 10 });
    render(<BudgetSafeguards />);
    expect(screen.getByText('Max Generations')).toBeInTheDocument();
    fireEvent.change(screen.getByRole('spinbutton', { name: 'Maximum tuning iterations' }), {
      target: { value: '12' },
    });
    expect(cfg().tuningMaxIterations).toBe(12);
  });
});

describe('BudgetSafeguards search budget follows the field the run reads', () => {
  it('simulated annealing edits the iteration count, which the run sends as max_iterations', () => {
    tunedBoostedTrees(['trees']);
    set({ tuningMethod: 'sim_anneal', tuningMaxIterations: 30, tuningGridSize: 5 });
    render(<BudgetSafeguards />);
    expect(screen.getByText('Max Iterations')).toBeInTheDocument();
    const input = screen.getByRole('spinbutton', { name: 'Maximum tuning iterations' });
    expect(input).toHaveValue(30);
    fireEvent.change(input, { target: { value: '45' } });
    expect(cfg().tuningMaxIterations).toBe(45);
    expect(cfg().tuningGridSize).toBe(5);
  });

  it('random search and racing edit the grid levels / sample count', () => {
    tunedBoostedTrees(['trees']);
    for (const method of ['random', 'race_anova', 'race_win_loss'] as const) {
      set({ tuningMethod: method, tuningMaxIterations: 30, tuningGridSize: 5 });
      const view = render(<BudgetSafeguards />);
      const input = screen.getByRole('spinbutton', { name: 'Maximum tuning iterations' });
      expect(input).toHaveValue(5);
      fireEvent.change(input, { target: { value: '8' } });
      expect(cfg().tuningGridSize).toBe(8);
      expect(cfg().tuningMaxIterations).toBe(30);
      view.unmount();
    }
  });
});

describe('BudgetSafeguards warnings', () => {
  it('warns when the estimate is above Max Model Fits, and stops when the limit is raised', () => {
    tunedBoostedTrees(['trees']);
    // 1 model x 50 iterations x 5 folds x 1 recipe = 250 fits.
    set({ tuningMethod: 'bayes', tuningMaxIterations: 50, cvFolds: 5, maxModelFits: 100 });
    render(<BudgetSafeguards />);
    expect(screen.getByTestId('budget-warning-fits')).toHaveTextContent('Estimated fits (250) exceed limit (100)');
    fireEvent.change(screen.getByRole('spinbutton', { name: /maximum total model fits/i }), {
      target: { value: '300' },
    });
    expect(screen.queryByTestId('budget-warning-fits')).toBeNull();
  });

  it('the Enforced switch flips the grid warning between the two wordings', () => {
    tunedBoostedTrees(['trees', 'tree_depth']);
    // 10 levels ^ 2 parameters = 100 combinations against a limit of 50.
    set({ tuningMethod: 'grid', tuningGridSize: 10, maxGridSize: 50, enforceMaxGridSize: false, maxModelFits: 10000 });
    render(<BudgetSafeguards />);
    expect(screen.getByTestId('budget-warning-grid')).toHaveTextContent('Grid size (100) exceeds limit (50)');
    expect(screen.queryByTestId('budget-warning-grid-enforced')).toBeNull();
    expect(screen.getByText('Warn only')).toBeInTheDocument();
    expect(screen.getByText('100 total combinations')).toBeInTheDocument();

    fireEvent.click(screen.getByRole('switch', { name: /enforce max grid size/i }));
    expect(cfg().enforceMaxGridSize).toBe(true);
    expect(screen.queryByTestId('budget-warning-grid')).toBeNull();
    expect(screen.getByTestId('budget-warning-grid-enforced')).toHaveTextContent(/100 → 50 via\s+random sampling/);
    expect(screen.getByText('Enforced')).toBeInTheDocument();
    expect(screen.getByText('100 combos → truncated to 50')).toBeInTheDocument();
  });

  it('shows no grid warning for a method that does not use a grid', () => {
    tunedBoostedTrees(['trees', 'tree_depth']);
    set({ tuningMethod: 'bayes', tuningGridSize: 10, maxGridSize: 50, enforceMaxGridSize: true, maxModelFits: 10000 });
    render(<BudgetSafeguards />);
    expect(screen.queryByTestId('budget-warning-grid')).toBeNull();
    expect(screen.queryByTestId('budget-warning-grid-enforced')).toBeNull();
  });
});
