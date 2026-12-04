/**
 * <PanelTier> `headline` + `revealRequest`.
 *
 * The headline row carries the few controls that matter most and must vanish
 * as soon as the full controls are open, so it never duplicates the panel.
 * `revealRequest` opens the controls (as if the user pressed "Customise →")
 * and only ever opens.
 */
import { describe, it, expect } from 'vitest';
import '@testing-library/jest-dom';
import { render, screen, fireEvent } from '@testing-library/react';
import { PanelTier } from '../PanelTier';

function revealOpen(text: string): boolean {
  const el = screen.getByText(text);
  let node: HTMLElement | null = el;
  while (node) {
    if (node.hasAttribute('aria-hidden')) return node.getAttribute('aria-hidden') !== 'true';
    node = node.parentElement;
  }
  return true;
}

function Subject({ request }: { request?: number }) {
  return (
    <PanelTier
      decision={<div>DECISION</div>}
      headline={<div>HEADLINE</div>}
      controls={<div>CONTROLS</div>}
      revealRequest={request}
    />
  );
}

describe('PanelTier headline row', () => {
  it('renders the headline while the controls are closed', () => {
    render(<Subject />);
    expect(screen.getByText('HEADLINE')).toBeInTheDocument();
    expect(revealOpen('CONTROLS')).toBe(false);
  });

  it('hides the headline once the controls are opened', () => {
    render(<Subject />);
    fireEvent.click(screen.getByRole('button', { name: /customise/i }));
    expect(revealOpen('CONTROLS')).toBe(true);
    expect(screen.queryByText('HEADLINE')).not.toBeInTheDocument();
  });

  it('shows the headline again when the controls are closed', () => {
    render(<Subject />);
    const customise = screen.getByRole('button', { name: /customise/i });
    fireEvent.click(customise);
    fireEvent.click(customise);
    expect(revealOpen('CONTROLS')).toBe(false);
    expect(screen.getByText('HEADLINE')).toBeInTheDocument();
  });
});

describe('PanelTier revealRequest', () => {
  it('a new positive request opens the controls', () => {
    const { rerender } = render(<Subject request={0} />);
    expect(revealOpen('CONTROLS')).toBe(false);
    rerender(<Subject request={1} />);
    expect(revealOpen('CONTROLS')).toBe(true);
    expect(screen.queryByText('HEADLINE')).not.toBeInTheDocument();
    // The hatch now reads as expanded, so the user can still collapse it.
    expect(screen.getByRole('button', { name: /customise/i })).toHaveAttribute('aria-expanded', 'true');
  });

  it('re-rendering with the same request value is a no-op after a manual collapse', () => {
    const { rerender } = render(<Subject request={1} />);
    expect(revealOpen('CONTROLS')).toBe(true);
    fireEvent.click(screen.getByRole('button', { name: /customise/i }));
    expect(revealOpen('CONTROLS')).toBe(false);
    rerender(<Subject request={1} />);
    expect(revealOpen('CONTROLS')).toBe(false);
    rerender(<Subject request={2} />);
    expect(revealOpen('CONTROLS')).toBe(true);
  });
});
