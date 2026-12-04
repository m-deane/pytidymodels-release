/**
 * W12: the live code preview shows expected signs and prediction
 * adjustments.
 *
 * A run sends `expected_signs` and `postprocessor`, and the executor applies
 * them with `Workflow.add_expected_signs()` and `Workflow.add_postprocessor()`.
 * Today the preview is generated without the Model section's settings, so a
 * script copied from it fits a different workflow from the one the dashboard
 * ran.
 */
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import '@testing-library/jest-dom';
import { cleanup, render } from '@testing-library/react';
import { LiveCodePreview } from '../../../../components/workflow/LiveCodePreview';
import { useWorkflowStore } from '../../../../store/workflowStore';
import { PREEM_PREDICTORS, seedPreemStore } from './preemStore';

beforeEach(() => {
  Element.prototype.scrollIntoView = vi.fn();
  seedPreemStore();
});

afterEach(() => {
  cleanup();
});

function previewText(): string {
  const { container } = render(<LiveCodePreview activeSection="model" />);
  return container.textContent ?? '';
}

describe('live code preview', () => {
  it('shows a plain workflow without sign or adjustment calls by default', () => {
    const code = previewText();
    expect(code).toContain('Workflow()');
    expect(code).not.toContain('add_expected_signs');
    expect(code).not.toContain('add_postprocessor');
  });

  it('adds add_expected_signs() when a sign is declared', () => {
    useWorkflowStore.getState().setExpectedSign(PREEM_PREDICTORS[0], 1);
    const code = previewText();
    expect(code).toContain('add_expected_signs(');
    expect(code).toMatch(new RegExp(`["']${PREEM_PREDICTORS[0]}["']:\\s*1\\b`));
  });

  it('adds add_postprocessor() when a clip bound is set', () => {
    useWorkflowStore.getState().setPostprocessor({ clipLower: '0' });
    const code = previewText();
    expect(code).toContain('add_postprocessor(');
  });
});
