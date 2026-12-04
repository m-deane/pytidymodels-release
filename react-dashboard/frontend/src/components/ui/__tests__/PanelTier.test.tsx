/**
 * <PanelTier> — local disclosure of a panel's controls and advanced blocks.
 *
 * Asserts:
 *  1. A panel starts with its decision summary only; controls and advanced are
 *     closed.
 *  2. "Customise" opens the controls; the "Advanced" button is offered only
 *     once the controls are open, and opens the advanced block.
 *  3. Closing the controls hides the advanced block with them.
 *  4. A panel without a controls tier offers its advanced button straight
 *     away.
 *
 * Visibility note: PanelTier keeps the controls/advanced blocks MOUNTED and
 * animates them via grid-template-rows (0fr↔1fr), so we assert on the open
 * state via the Reveal wrapper's `aria-hidden` rather than DOM removal.
 */
import { describe, it, expect } from 'vitest';
import { render, screen, fireEvent } from '@testing-library/react';
import '@testing-library/jest-dom';
import { PanelTier } from '../PanelTier';

function setup() {
  return render(
    <PanelTier
      decision={<div>DECISION</div>}
      controls={<div>CONTROLS</div>}
      advanced={<div>ADVANCED</div>}
    />,
  );
}

// A block is "shown" when its content is present AND its Reveal wrapper is not
// aria-hidden (the decision summary is always shown and unwrapped).
function revealOpen(text: string): boolean {
  const el = screen.getByText(text);
  // walk up to the Reveal wrapper that carries aria-hidden
  let node: HTMLElement | null = el;
  while (node) {
    if (node.hasAttribute('aria-hidden')) return node.getAttribute('aria-hidden') !== 'true';
    node = node.parentElement;
  }
  return true; // not wrapped (e.g. the decision summary) → always visible
}

describe('PanelTier default state', () => {
  it('shows the decision only; controls and advanced are closed', () => {
    setup();
    expect(screen.getByText('DECISION')).toBeInTheDocument();
    expect(revealOpen('CONTROLS')).toBe(false);
    expect(revealOpen('ADVANCED')).toBe(false);
  });

  it('offers the controls button and not yet the advanced one', () => {
    setup();
    expect(screen.getByRole('button', { name: /Customise/ })).toHaveAttribute('aria-expanded', 'false');
    expect(screen.queryByRole('button', { name: /Advanced/ })).toBeNull();
  });

  it('takes no level from outside: an extra `depth` prop changes nothing', () => {
    // Callers written against the earlier API may still pass a level.
    const Legacy = PanelTier as unknown as (props: Record<string, unknown>) => React.JSX.Element;
    render(<Legacy depth={3} decision={<div>D</div>} controls={<div>C</div>} advanced={<div>A</div>} />);
    expect(revealOpen('C')).toBe(false);
    expect(revealOpen('A')).toBe(false);
  });
});

describe('PanelTier disclosure buttons', () => {
  it('Customise opens the controls, then Advanced opens the advanced block', () => {
    setup();
    const customise = screen.getByRole('button', { name: /Customise/ });
    fireEvent.click(customise);
    expect(revealOpen('CONTROLS')).toBe(true);
    expect(customise).toHaveAttribute('aria-expanded', 'true');

    const advanced = screen.getByRole('button', { name: 'Advanced settings' });
    expect(advanced).toHaveAttribute('aria-expanded', 'false');
    expect(revealOpen('ADVANCED')).toBe(false);
    fireEvent.click(advanced);
    expect(revealOpen('ADVANCED')).toBe(true);
    expect(advanced).toHaveAttribute('aria-expanded', 'true');
  });

  it('closing the controls hides the advanced block and its button', () => {
    setup();
    const customise = screen.getByRole('button', { name: /Customise/ });
    fireEvent.click(customise);
    fireEvent.click(screen.getByRole('button', { name: 'Advanced settings' }));
    expect(revealOpen('ADVANCED')).toBe(true);

    fireEvent.click(customise);
    expect(revealOpen('CONTROLS')).toBe(false);
    expect(revealOpen('ADVANCED')).toBe(false);
    expect(screen.queryByRole('button', { name: 'Advanced settings' })).toBeNull();

    // Reopening the controls brings the advanced block back as it was left.
    fireEvent.click(customise);
    expect(revealOpen('ADVANCED')).toBe(true);
  });

  it('a panel with no controls tier offers its advanced button straight away', () => {
    render(
      <PanelTier
        decision={<div>D</div>}
        advanced={<div>ONLY-ADVANCED</div>}
        advancedHatchLabel="Prediction intervals ▸"
      />,
    );
    expect(screen.queryByRole('button', { name: /Customise/ })).toBeNull();
    const hatch = screen.getByRole('button', { name: /Prediction intervals/ });
    expect(revealOpen('ONLY-ADVANCED')).toBe(false);
    fireEvent.click(hatch);
    expect(revealOpen('ONLY-ADVANCED')).toBe(true);
  });

  it('renders a custom controls button label', () => {
    render(
      <PanelTier
        decision={<div>D</div>}
        controls={<div>C</div>}
        controlsHatchLabel="Show data details →"
      />,
    );
    expect(screen.getByRole('button', { name: /Show data details/ })).toBeInTheDocument();
  });

  it('renders the always-on strip whatever is open', () => {
    render(
      <PanelTier decision={<div>D</div>} controls={<div>C</div>} cost={<div>ALWAYS</div>} />,
    );
    expect(revealOpen('ALWAYS')).toBe(true);
    fireEvent.click(screen.getByRole('button', { name: /Customise/ }));
    expect(revealOpen('ALWAYS')).toBe(true);
  });
});
