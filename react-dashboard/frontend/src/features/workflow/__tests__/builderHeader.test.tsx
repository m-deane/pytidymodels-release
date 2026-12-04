/**
 * <BuilderHeader>: the ONE sticky band.
 *
 * Spine pills are a keyboard tablist with a non-colour status glyph + ARIA
 * word; the band offers no level control (the builder has one layout);
 * secondary actions live in the ⋯ overflow menu with the destructive Clear all
 * LAST.
 */
import { describe, it, expect, vi } from 'vitest';
import '@testing-library/jest-dom';
import { render, screen, fireEvent, within } from '@testing-library/react';
import { BuilderHeader, type BuilderHeaderProps } from '../builder/BuilderHeader';

function makeProps(over: Partial<BuilderHeaderProps> = {}): BuilderHeaderProps {
  return {
    activeSection: 'data',
    sectionState: {
      data: { status: 'complete', summary: 'Target: sales' },
      recipe: { status: 'partial', summary: '2 steps' },
      model: { status: 'complete', summary: 'Linear Regression (sklearn)' },
      split: { status: 'complete', summary: '80/20 time split' },
      tuning: { status: 'empty', summary: 'No tuning' },
      execute: { status: 'blocked', summary: 'Pick a target to run' },
    },
    onNavigate: vi.fn(),
    executeGateReason: 'Select an Outcome (target) column first',
    requiredMet: 2,
    requiredTotal: 3,
    showCode: false,
    onToggleCode: vi.fn(),
    onOpenWizard: vi.fn(),
    onSaveTemplate: vi.fn(),
    canSaveTemplate: true,
    onClearAll: vi.fn(),
    ...over,
  };
}

describe('BuilderHeader', () => {
  it('renders the six section pills as a tablist carrying status words (never colour alone)', () => {
    render(<BuilderHeader {...makeProps()} />);
    const tablist = screen.getByRole('tablist', { name: /section navigation/i });
    const tabs = within(tablist).getAllByRole('tab');
    expect(tabs).toHaveLength(6);
    expect(tabs[0]).toHaveAttribute('aria-label', expect.stringMatching(/Data section — complete/));
    expect(tabs[1]).toHaveAttribute('aria-label', expect.stringMatching(/in progress/));
    expect(tabs[4]).toHaveAttribute('aria-label', expect.stringMatching(/not started/));
    expect(tabs[5]).toHaveAttribute('aria-label', expect.stringMatching(/blocked — Select an Outcome/));
    // H-P1-18: the gated Execute pill is aria-disabled (not `disabled`) so a tap can explain itself.
    expect(tabs[5]).toHaveAttribute('aria-disabled', 'true');
  });

  it('clicking a pill navigates; the gated Execute pill does not', () => {
    const onNavigate = vi.fn();
    render(<BuilderHeader {...makeProps({ onNavigate })} />);
    fireEvent.click(screen.getByRole('tab', { name: /^Recipe section/ }));
    expect(onNavigate).toHaveBeenCalledWith('recipe');
    fireEvent.click(screen.getByRole('tab', { name: /^Execute section/ }));
    expect(onNavigate).toHaveBeenCalledTimes(1);
  });

  it('arrow keys move focus along the spine (roving tabindex)', () => {
    render(<BuilderHeader {...makeProps()} />);
    const data = screen.getByRole('tab', { name: /^Data section/ });
    const recipe = screen.getByRole('tab', { name: /^Recipe section/ });
    expect(data).toHaveAttribute('tabindex', '0');
    expect(recipe).toHaveAttribute('tabindex', '-1');
    data.focus();
    fireEvent.keyDown(data, { key: 'ArrowRight' });
    expect(document.activeElement).toBe(recipe);
    fireEvent.keyDown(recipe, { key: 'End' });
    expect(document.activeElement).toBe(screen.getByRole('tab', { name: /^Execute section/ }));
  });

  it('carries no level control: the tools are Code, AI and the ⋯ menu', () => {
    render(<BuilderHeader {...makeProps()} />);
    expect(screen.queryByRole('radiogroup')).toBeNull();
    expect(screen.queryAllByRole('radio')).toHaveLength(0);
    const header = screen.getByTestId('builder-header');
    const toolNames = within(header)
      .getAllByRole('button')
      .map((b) => b.getAttribute('aria-label'));
    expect(toolNames).toEqual([
      'Show live code preview',
      'Setup workflow with AI wizard',
      'More workflow actions',
    ]);
  });

  it('the aggregate caption reports required progress', () => {
    render(<BuilderHeader {...makeProps()} />);
    expect(screen.getByRole('status', { name: /2 of 3 required steps complete/ })).toBeInTheDocument();
  });

  it('pins under the floating header and marks stepper pills for coarse 44pt hits', () => {
    render(<BuilderHeader {...makeProps()} />);
    const header = screen.getByTestId('builder-header');
    expect(header.className).toContain('top-[var(--chrome-header)]');
    // H-P1-17: one row in both orientations (was portrait-stacked, landscape-row).
    expect(header.firstElementChild?.className).toContain('flex-row');
    const tabs = screen.getAllByRole('tab');
    for (const tab of tabs) {
      expect(tab.className).toContain('shell-hit');
    }
    // The tool buttons carry the same coarse-pointer hit class.
    expect(screen.getByRole('button', { name: /show live code preview/i }).className).toContain('shell-hit');
    expect(screen.getByRole('button', { name: /more workflow actions/i }).className).toContain('shell-hit');
  });

  it('the ⋯ menu carries Save template then Clear all (destructive last) and closes on Escape', () => {
    const onSaveTemplate = vi.fn();
    const onClearAll = vi.fn();
    render(<BuilderHeader {...makeProps({ onSaveTemplate, onClearAll })} />);
    fireEvent.click(screen.getByRole('button', { name: /more workflow actions/i }));
    const items = screen.getAllByRole('menuitem');
    // H-P1-17: Code and AI sit first in the menu for portrait (CSS-hidden elsewhere).
    expect(items.map((i) => i.textContent?.trim())).toEqual([
      'Show live code',
      'Setup with AI',
      'Save workflow as template',
      'Clear all',
    ]);
    fireEvent.click(items[2]);
    expect(onSaveTemplate).toHaveBeenCalled();
    expect(screen.queryByRole('menu')).not.toBeInTheDocument();
    fireEvent.click(screen.getByRole('button', { name: /more workflow actions/i }));
    fireEvent.keyDown(document, { key: 'Escape' });
    expect(screen.queryByRole('menu')).not.toBeInTheDocument();
  });

  it('Code toggle and Setup with AI are direct, labelled buttons', () => {
    const onToggleCode = vi.fn();
    const onOpenWizard = vi.fn();
    render(<BuilderHeader {...makeProps({ onToggleCode, onOpenWizard })} />);
    fireEvent.click(screen.getByRole('button', { name: /show live code preview/i }));
    expect(onToggleCode).toHaveBeenCalled();
    fireEvent.click(screen.getByRole('button', { name: /setup workflow with ai wizard/i }));
    expect(onOpenWizard).toHaveBeenCalled();
  });
});
