/**
 * R7: result-changing defaults are visible in the main WorkflowSet panel
 * and still start at the library values.
 */
import { describe, it, expect, beforeEach } from 'vitest';
import '@testing-library/jest-dom';
import { render, screen } from '@testing-library/react';
import { WorkflowSetConfiguration } from '../../../features/workflow/builder/WorkflowSetConfiguration';
import { useWorkflowStore } from '../../../store/workflowStore';

describe('result-changing defaults', () => {
  beforeEach(() => {
    useWorkflowStore.getState().resetWorkflow();
  });

  it('shows the library defaults with help in the main WorkflowSet panel', () => {
    render(<WorkflowSetConfiguration />);

    const panel = screen.getByTestId('workflowset-configuration');
    const prep = screen.getByRole('switch', {
      name: 'Apply recipe separately per group (per_group_prep)',
    });
    const fallback = screen.getByRole('switch', { name: 'Allow pooled recipe fallback' });
    const minSize = screen.getByRole('spinbutton', { name: 'Minimum group size (min_group_size)' });
    const cv = screen.getByRole('checkbox', { name: 'Include CV metrics (include_cv_metrics)' });

    expect(panel).toContainElement(prep);
    expect(panel).toContainElement(fallback);
    expect(panel).toContainElement(minSize);
    expect(panel).toContainElement(cv);

    expect(prep).toHaveAttribute('aria-checked', 'true');
    expect(fallback).toHaveAttribute('aria-checked', 'false');
    expect(minSize).toHaveValue(30);
    expect(cv).not.toBeChecked();

    expect(panel).toHaveTextContent('Default on');
    expect(panel).toHaveTextContent('Default off');
    expect(panel).toHaveTextContent('Default 30');
    expect(panel).toHaveTextContent('Default is 1 (sequential)');
    expect(panel).toHaveTextContent('Several models are fit at once');
    expect(panel).toHaveTextContent('120 or more groups cap');
    expect(panel).toHaveTextContent('4 workers');

    expect(useWorkflowStore.getState().workflowSetConfig.perGroupPrep).toBe(true);
    expect(useWorkflowStore.getState().workflowSetConfig.allowPooledFallback).toBe(false);
    expect(useWorkflowStore.getState().workflowSetConfig.minGroupSize).toBe(30);
    expect(useWorkflowStore.getState().workflowSetConfig.parallelWorkers).toBe(1);
    expect(useWorkflowStore.getState().timeSeriesSplitConfig.includeCvMetrics).toBe(false);
  });
});
