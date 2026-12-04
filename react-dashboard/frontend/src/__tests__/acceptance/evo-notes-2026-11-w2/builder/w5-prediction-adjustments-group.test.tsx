/**
 * W5: the Model section has one collapsible "Prediction adjustments" group.
 *
 * Today "Expected signs" and the clip / round / threshold / calibration panel
 * (itself titled "Prediction adjustments") are two always-open blocks under the
 * model list, with no help buttons. Done when both sit inside one group named
 * "Prediction adjustments" that a button expands and collapses, "Expected
 * signs" keeps its name, and each block explains its options from "?" help
 * buttons.
 */
import { afterEach, beforeEach, describe, expect, it } from 'vitest';
import '@testing-library/jest-dom';
import { cleanup, fireEvent, render, screen, within } from '@testing-library/react';
import { ModelManager } from '../../../../features/workflow/builder/ModelManager';
import { PREEM_PREDICTORS, seedPreemStore } from './preemStore';

beforeEach(() => {
  seedPreemStore();
});

afterEach(() => {
  cleanup();
});

function groupToggle(): HTMLElement {
  return screen.getByRole('button', { name: /prediction adjustments/i });
}

function expandGroup(): void {
  const toggle = groupToggle();
  if (toggle.getAttribute('aria-expanded') !== 'true') fireEvent.click(toggle);
  expect(groupToggle()).toHaveAttribute('aria-expanded', 'true');
}

describe('Model section prediction adjustments', () => {
  it('has a "Prediction adjustments" button that expands and collapses the group', () => {
    render(<ModelManager />);
    const before = groupToggle().getAttribute('aria-expanded');
    expect(['true', 'false']).toContain(before);
    fireEvent.click(groupToggle());
    expect(groupToggle().getAttribute('aria-expanded')).toBe(before === 'true' ? 'false' : 'true');
  });

  it('holds Expected signs and the clip, round and threshold fields when expanded', () => {
    render(<ModelManager />);
    expandGroup();
    const signs = screen.getByTestId('expected-signs-editor');
    expect(within(signs).getByRole('heading', { name: 'Expected signs' })).toBeInTheDocument();
    expect(within(signs).getByLabelText(PREEM_PREDICTORS[0])).toBeInTheDocument();
    const adjustments = screen.getByTestId('postprocessor-editor');
    expect(within(adjustments).getByLabelText('Clip lower')).toBeInTheDocument();
    expect(within(adjustments).getByLabelText('Threshold')).toBeInTheDocument();
  });

  it('explains the options from help buttons in both blocks', () => {
    render(<ModelManager />);
    expandGroup();
    const signs = screen.getByTestId('expected-signs-editor');
    expect(within(signs).getAllByRole('button', { name: /help/i }).length).toBeGreaterThanOrEqual(1);
    const adjustments = screen.getByTestId('postprocessor-editor');
    // Clip, rounding, threshold and calibration each need their own note.
    expect(within(adjustments).getAllByRole('button', { name: /help/i }).length).toBeGreaterThanOrEqual(4);
  });
});
