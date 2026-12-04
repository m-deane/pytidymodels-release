import { describe, it, expect, beforeEach } from 'vitest';
import { render, screen, fireEvent } from '@testing-library/react';
import '@testing-library/jest-dom';



import { TuningConfigPanel } from '../TuningConfigPanel';
import { useWorkflowStore } from '../../../store/workflowStore';

/**
 * Report rows 18/21 — win/loss racing has no "margin" control: RaceControl only
 * has `alpha` (significance level of the win/loss binomial test), so the knob is
 * labelled for what it is; the primary-metric selector offers WAPE, which the
 * backend metric registry resolves by name.
 */
describe('TuningConfigPanel — racing alpha label and WAPE metric', () => {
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

  it('labels the win/loss knob as a significance level, not a margin', () => {
    render(<TuningConfigPanel />);
    expect(screen.getByLabelText(/Significance level \(alpha\) for win\/loss racing/i)).toBeInTheDocument();
    expect(screen.queryByLabelText(/Minimum margin/i)).toBeNull();
    expect(screen.queryByText(/^Minimum Margin$/i)).toBeNull();
  });

  it('offers WAPE in the primary metric selector', () => {
    render(<TuningConfigPanel />);
    const select = screen.getByLabelText(/Primary metric for model selection/i) as HTMLElement;
    fireEvent.click(select);
    expect(screen.getAllByText(/WAPE/).length).toBeGreaterThan(0);
  });
});
