/**
 * W1: the builder header has no Guided / Standard / Expert control.
 *
 * Today the header band carries a "Builder depth" radio group with three
 * buttons that switch every section between three layouts. Done when the band
 * renders no such control; the section pills and the tools stay.
 */
import { describe, expect, it, vi } from 'vitest';
import '@testing-library/jest-dom';
import { render, screen } from '@testing-library/react';
import { BuilderHeader, type BuilderHeaderProps } from '../../../../features/workflow/builder/BuilderHeader';

function headerProps(): BuilderHeaderProps {
  // Built as a loose record so the test compiles whether or not the header
  // still declares the depth props.
  const props: Record<string, unknown> = {
    activeSection: 'data',
    sectionState: {
      data: { status: 'complete', summary: 'Target: target' },
      recipe: { status: 'empty', summary: 'No preprocessing steps' },
      model: { status: 'complete', summary: 'Linear Regression (sklearn)' },
      split: { status: 'complete', summary: '80/20 time split' },
      tuning: { status: 'empty', summary: 'No tuning' },
      execute: { status: 'complete', summary: 'Ready' },
    },
    onNavigate: vi.fn(),
    requiredMet: 3,
    requiredTotal: 3,
    depth: 1,
    onDepthChange: vi.fn(),
    showCode: false,
    onToggleCode: vi.fn(),
    onOpenWizard: vi.fn(),
    onSaveTemplate: vi.fn(),
    canSaveTemplate: true,
    onClearAll: vi.fn(),
  };
  return props as unknown as BuilderHeaderProps;
}

describe('builder header', () => {
  it('offers no Guided / Standard / Expert control', () => {
    render(<BuilderHeader {...headerProps()} />);
    expect(screen.queryByTestId('depth-picker')).toBeNull();
    expect(screen.queryByRole('radiogroup', { name: /builder depth/i })).toBeNull();
    for (const label of ['Guided', 'Standard', 'Expert']) {
      expect(screen.queryByRole('radio', { name: label })).toBeNull();
      expect(screen.queryByRole('button', { name: label })).toBeNull();
    }
  });

  it('keeps the six section pills and the code and AI tools', () => {
    render(<BuilderHeader {...headerProps()} />);
    expect(screen.getAllByRole('tab')).toHaveLength(6);
    expect(screen.getByRole('button', { name: /show live code preview/i })).toBeInTheDocument();
    expect(screen.getByRole('button', { name: /setup workflow with ai wizard/i })).toBeInTheDocument();
  });
});
