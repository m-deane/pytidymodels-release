/**
 * W6: "Budget & safeguards" has left the Tuning panel.
 *
 * Today the group (grid levels or max iterations, Max Model Fits, Max Grid
 * Size and their warnings) lives in the Tuning panel and renders only while
 * tuning is on with a parameter marked to tune. The note moves it to the
 * Execute section, always displayed; the Execute half is checked in the
 * browser by `w6-budget-safeguards-in-execute.spec.ts`. Here: with tuning
 * active, the Tuning panel keeps its Method controls and no longer holds the
 * group.
 */
import { afterEach, beforeEach, describe, expect, it } from 'vitest';
import '@testing-library/jest-dom';
import { cleanup, render, screen } from '@testing-library/react';
import { TuningConfigPanel } from '../../../../components/workflow/TuningConfigPanel';
import { getModelDefinition } from '../../../../data/modelDefinitions';
import { buildModelConfig } from '../../../../features/workflow/builder/modelFactory';
import { useWorkflowStore } from '../../../../store/workflowStore';
import { seedPreemStore } from './preemStore';

beforeEach(() => {
  seedPreemStore();
  const def = getModelDefinition('boost_tree');
  if (!def) throw new Error('boost_tree is missing from the model catalogue');
  const store = useWorkflowStore.getState();
  const model = buildModelConfig(def, []);
  store.setModels([model]);
  store.updateModelParam(model.id, 'trees', { tune: true });
  store.setWorkflowSetConfig({ tuningMethod: 'grid', tuningGridSize: 5 });
});

afterEach(() => {
  cleanup();
});

describe('Tuning panel with tuning active', () => {
  it('keeps the Method controls', () => {
    render(<TuningConfigPanel />);
    expect(screen.getByText('Method', { selector: 'legend' })).toBeInTheDocument();
  });

  it('no longer holds the Budget & safeguards group', () => {
    render(<TuningConfigPanel />);
    expect(screen.queryByTestId('tuning-cluster-budget')).toBeNull();
    expect(screen.queryByText('Budget & safeguards')).toBeNull();
    expect(screen.queryByLabelText(/maximum total model fits/i)).toBeNull();
    expect(screen.queryByLabelText(/^maximum grid size$/i)).toBeNull();
  });
});
