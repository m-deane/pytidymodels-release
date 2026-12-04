/**
 * Interval metrics (interval_coverage, winkler_score) are offered as primary
 * tuning metrics and write their canonical registry names to the store.
 */

import { describe, it, expect, beforeEach, vi } from 'vitest';
import { render, screen, act, fireEvent } from '@testing-library/react';
import '@testing-library/jest-dom';

const MOTION_ONLY_PROPS = new Set([
  'initial', 'animate', 'exit', 'transition', 'variants', 'layout', 'layoutId',
  'whileHover', 'whileTap', 'whileFocus', 'whileInView', 'drag',
]);
vi.mock('framer-motion', () => ({
  motion: new Proxy(
    {},
    {
      get: () =>
        ({ children, ...props }: Record<string, unknown> & { children?: React.ReactNode }) => {
          const domProps = Object.fromEntries(
            Object.entries(props).filter(([k]) => !MOTION_ONLY_PROPS.has(k)),
          );
          return <div {...domProps}>{children}</div>;
        },
    },
  ),
  AnimatePresence: ({ children }: { children: React.ReactNode }) => <>{children}</>,
}));

import { TuningConfigPanel } from '../TuningConfigPanel';
import { useWorkflowStore } from '../../../store/workflowStore';

describe('TuningConfigPanel primary-metric options include interval metrics', () => {
  beforeEach(() => {
    const store = useWorkflowStore.getState();
    store.resetWorkflow();
    store.setModels([
      {
        id: 'm1',
        name: 'Forest',
        type: 'rand_forest',
        engine: 'sklearn',
        enabled: true,
        params: [{ name: 'min_n', value: 5, tune: true, tuneRange: [2, 20], tuneScale: 'linear' }],
      },
    ]);
    store.setWorkflowSetConfig({ tuningMethod: 'bayes', tuningMaxIterations: 25 });
  });

  it('lists interval_coverage and winkler_score and stores the selection', () => {
    render(<TuningConfigPanel />);
    const select = screen.getByRole('combobox', { name: /Primary metric for model selection/i });
    const values = Array.from(select.querySelectorAll('option')).map((o) => o.getAttribute('value'));
    expect(values).toContain('interval_coverage');
    expect(values).toContain('winkler_score');
    act(() => {
      fireEvent.change(select, { target: { value: 'winkler_score' } });
    });
    expect(useWorkflowStore.getState().workflowSetConfig.primaryMetric).toBe('winkler_score');
    expect(useWorkflowStore.getState().workflowSetConfig.metrics).toContain('winkler_score');
  });

  it('adds a scaled primary metric to the posted metrics list', () => {
    render(<TuningConfigPanel />);
    const select = screen.getByRole('combobox', { name: /Primary metric for model selection/i });
    act(() => {
      fireEvent.change(select, { target: { value: 'mase' } });
    });
    const config = useWorkflowStore.getState().workflowSetConfig;
    expect(config.primaryMetric).toBe('mase');
    expect(config.metrics).toEqual(expect.arrayContaining(['rmse', 'mae', 'rsq', 'smape', 'mase']));
  });
});
