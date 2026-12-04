import { describe, it, expect, beforeEach } from 'vitest';
import { render, screen, fireEvent } from '@testing-library/react';
import '@testing-library/jest-dom';

import { TuningConfigPanel } from '../TuningConfigPanel';
import { useWorkflowStore } from '../../../store/workflowStore';

/**
 * The backend now computes rmsse inside tuning (the fold's training outcome is
 * threaded into the metric set), so the primary-metric selector offers it.
 * interval_coverage / winkler_score stay out: the backend registry does not
 * resolve them by name, and bias has no py_yardstick function.
 */
describe('TuningConfigPanel — RMSSE primary metric', () => {
  beforeEach(() => {
    const store = useWorkflowStore.getState();
    store.resetWorkflow();
    store.setModels([
      {
        id: 'm1',
        name: 'Ridge',
        type: 'linear_reg',
        engine: 'sklearn',
        enabled: true,
        params: [{ name: 'penalty', value: 1, tune: true, tuneRange: [0.001, 1], tuneScale: 'log' }],
      },
    ]);
    store.setWorkflowSetConfig({ tuningMethod: 'race_win_loss', tuningMaxIterations: 25 });
  });

  it('offers RMSSE in the primary metric selector', () => {
    render(<TuningConfigPanel />);
    fireEvent.click(screen.getByLabelText(/Primary metric for model selection/i));
    expect(screen.getAllByText(/RMSSE/).length).toBeGreaterThan(0);
  });
});
