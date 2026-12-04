/**
 * Report 08 T3: one-tap Add for lag, rolling and a selection step from the
 * Recipe Studio toolbar. Each tap adds the step at its pipeline stage and
 * opens its settings in the inspector.
 */
import { describe, it, expect, beforeEach, afterEach, vi } from 'vitest';
import { render, screen, fireEvent, cleanup } from '@testing-library/react';
import { MemoryRouter } from 'react-router-dom';
import '@testing-library/jest-dom';

import { RecipeStudio } from '../RecipeStudio';
import { useWorkflowStore } from '../../../../store/workflowStore';

beforeEach(() => {
  vi.stubGlobal('fetch', vi.fn().mockResolvedValue({ ok: false, json: async () => [] }));
  Element.prototype.scrollIntoView = vi.fn();
  useWorkflowStore.getState().resetWorkflow();
  const store = useWorkflowStore.getState();
  store.setRecipes([{ id: 'r1', name: 'R', formula: 'y ~ .', steps: [] }]);
});

afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
});

function steps() {
  return useWorkflowStore.getState().recipes[0].steps;
}

describe('toolbar one-tap Add', () => {
  it.each([
    ['step_lag', 'Lag Features'],
    ['step_rolling', 'Rolling Statistics'],
    ['step_vif', 'VIF Filter'],
  ])('%s: one tap adds the step and opens its settings', (type, name) => {
    render(
      <MemoryRouter>
        <RecipeStudio />
      </MemoryRouter>,
    );
    fireEvent.click(screen.getByTestId(`toolbar-quick-add-${type}`));
    expect(steps().map((s) => s.type)).toEqual([type]);
    expect(screen.getAllByTestId('recipe-inspector-drawer').length).toBeGreaterThan(0);
    expect(screen.getAllByText(name).length).toBeGreaterThan(0);
    expect(screen.getByTestId('step-editor')).toBeInTheDocument();
  });

  it('three taps add all three steps without opening the library', () => {
    render(
      <MemoryRouter>
        <RecipeStudio />
      </MemoryRouter>,
    );
    for (const t of ['step_lag', 'step_rolling', 'step_vif']) {
      fireEvent.click(screen.getByTestId(`toolbar-quick-add-${t}`));
    }
    expect(steps().map((s) => s.type).sort()).toEqual(['step_lag', 'step_rolling', 'step_vif']);
    expect(screen.queryByTestId('step-library-palette')).not.toBeInTheDocument();
  });
});
