/**
 * P2-6 acceptance — BatchMatrix is a pure VIEW over recipes × models × mode.
 *
 * Asserts:
 *  1. Toggling a cell adds/removes a pairing by flipping the model's `enabled`
 *     flag through the EXISTING `updateModel` setter (the cell-toggle ↔ store
 *     mapping) — no second write path.
 *  2. Closing (unmounting) the matrix WITHOUT touching a cell leaves the config
 *     byte-identical (pure view — no hidden state, same object references).
 *  3. `mode:'individual'` renders the diagonal (only recipe[i]×model[i] active);
 *     off-diagonal cells are not toggleable.
 *  4. Fit counts render with tabular-nums (.num).
 */
import { describe, it, expect, beforeEach } from 'vitest';
import { render, screen, fireEvent, cleanup } from '@testing-library/react';
import '@testing-library/jest-dom';
import { BatchMatrix } from '../BatchMatrix';
import { useWorkflowStore, type RecipeConfig, type ModelConfig } from '../../../store/workflowStore';

function seed(recipes: RecipeConfig[], models: ModelConfig[], mode: 'cross' | 'individual') {
  useWorkflowStore.getState().setRecipes(recipes);
  useWorkflowStore.getState().setModels(models);
  useWorkflowStore.getState().setWorkflowSetConfig({ mode });
}

const RECIPES: RecipeConfig[] = [
  { id: 'r1', name: 'Lag recipe', formula: 'sales ~ .', steps: [] },
  { id: 'r2', name: 'Plain recipe', formula: 'sales ~ .', steps: [] },
];

const MODELS: ModelConfig[] = [
  { id: 'm1', name: 'Linear', type: 'linear_reg', engine: 'sklearn', params: [], enabled: true },
  { id: 'm2', name: 'XGBoost', type: 'boost_tree', engine: 'xgboost', params: [], enabled: true },
];

beforeEach(() => {
  useWorkflowStore.getState().resetWorkflow();
  cleanup();
});

describe('BatchMatrix — pure view + cell toggle (P2-6)', () => {
  it('toggling a cell flips the model enabled flag via updateModel', () => {
    seed(RECIPES, MODELS, 'cross');
    render(<BatchMatrix />);

    // Cell r1 × m2 (XGBoost) is active (model enabled).
    const cell = screen.getByLabelText('Lag recipe × XGBoost active');
    fireEvent.click(cell);

    // The store now has m2 disabled — pairing removed.
    const m2 = useWorkflowStore.getState().models.find((m) => m.id === 'm2');
    expect(m2?.enabled).toBe(false);
    // m1 untouched.
    expect(useWorkflowStore.getState().models.find((m) => m.id === 'm1')?.enabled).toBe(true);
  });

  it('toggling the same cell twice restores enabled (round-trip)', () => {
    seed(RECIPES, MODELS, 'cross');
    render(<BatchMatrix />);
    const cell = () => screen.getByLabelText(/Lag recipe × XGBoost/);
    fireEvent.click(cell());
    expect(useWorkflowStore.getState().models.find((m) => m.id === 'm2')?.enabled).toBe(false);
    fireEvent.click(cell());
    expect(useWorkflowStore.getState().models.find((m) => m.id === 'm2')?.enabled).toBe(true);
  });

  it('opening then closing WITHOUT toggling leaves config byte-identical (same refs)', () => {
    seed(RECIPES, MODELS, 'cross');
    const recipesRef = useWorkflowStore.getState().recipes;
    const modelsRef = useWorkflowStore.getState().models;
    const wfRef = useWorkflowStore.getState().workflowSetConfig;

    const { unmount } = render(<BatchMatrix />);
    unmount(); // "closing" the matrix

    const s = useWorkflowStore.getState();
    expect(s.recipes).toBe(recipesRef);
    expect(s.models).toBe(modelsRef);
    expect(s.workflowSetConfig).toBe(wfRef);
  });

  it('mode:individual renders the diagonal — off-diagonal not toggleable', () => {
    seed(RECIPES, MODELS, 'individual');
    render(<BatchMatrix />);

    // Diagonal r1×m1 and r2×m2 active; off-diagonal inactive.
    expect(screen.getByLabelText('Lag recipe × Linear active')).toBeInTheDocument();
    expect(screen.getByLabelText('Plain recipe × XGBoost active')).toBeInTheDocument();
    const offDiag = screen.getByLabelText('Lag recipe × XGBoost inactive');
    expect(offDiag).toBeDisabled();

    // Clicking an off-diagonal cell does nothing (not toggleable).
    const before = JSON.stringify(useWorkflowStore.getState().models);
    fireEvent.click(offDiag);
    expect(JSON.stringify(useWorkflowStore.getState().models)).toEqual(before);
  });

  it('renders fit counts with tabular-nums', () => {
    seed(RECIPES, MODELS, 'cross');
    const { container } = render(<BatchMatrix />);
    const nums = container.querySelectorAll('.num.tabular-nums');
    expect(nums.length).toBeGreaterThan(0);
  });

  it('shows a hint when there are no models', () => {
    seed(RECIPES, [], 'cross');
    render(<BatchMatrix />);
    expect(screen.getByText(/Add at least one recipe and one model/i)).toBeInTheDocument();
  });
});
