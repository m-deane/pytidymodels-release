/**
 * Tests for ContextualTooltip component.
 *
 * Verifies:
 * - aria-describedby on trigger matches tooltip id (QW-9 fix)
 * - Tooltip has correct role="tooltip"
 * - Children are rendered
 * - Tooltip text is displayed on hover
 */

import { describe, it, expect, vi, beforeEach } from 'vitest';
import { render, screen, fireEvent, act } from '@testing-library/react';
import '@testing-library/jest-dom';
import { ContextualTooltip } from '../common/ContextualTooltip';

// ---------------------------------------------------------------
// Mock framer-motion to avoid animation complexity in tests
// ---------------------------------------------------------------

vi.mock('framer-motion', () => ({
  motion: {
    div: ({ children, ...props }: React.HTMLAttributes<HTMLDivElement> & { children?: React.ReactNode }) => <div {...props}>{children}</div>,
  },
  AnimatePresence: ({ children }: { children: React.ReactNode }) => <>{children}</>,
}));

// ---------------------------------------------------------------
// Mock onboarding store
// ---------------------------------------------------------------

vi.mock('../../store/onboardingStore', () => ({
  useOnboardingStore: () => ({
    dismissedTooltips: [],
    dismissTooltip: vi.fn(),
    hasSeenWizard: false,
  }),
}));

// ---------------------------------------------------------------
// Tests
// ---------------------------------------------------------------

describe('ContextualTooltip', () => {
  beforeEach(() => {
    vi.useFakeTimers();
  });

  afterEach(() => {
    vi.useRealTimers();
    vi.clearAllMocks();
  });

  describe('children rendering', () => {
    it('renders children', () => {
      render(
        <ContextualTooltip content="Helpful tip">
          <button>Click me</button>
        </ContextualTooltip>
      );

      expect(screen.getByRole('button', { name: 'Click me' })).toBeTruthy();
    });

    it('applies className to wrapper', () => {
      const { container } = render(
        <ContextualTooltip content="Tip" className="my-class">
          <span>content</span>
        </ContextualTooltip>
      );

      expect(container.querySelector('.my-class')).toBeTruthy();
    });
  });

  describe('aria-describedby accessibility', () => {
    it('sets aria-describedby on trigger when tooltip is visible', async () => {
      render(
        <ContextualTooltip content="Tooltip content" delay={0}>
          <button>Trigger</button>
        </ContextualTooltip>
      );

      const wrapper = screen.getByText('Trigger').closest('div')!.parentElement!;

      // Hover to show tooltip
      fireEvent.mouseEnter(wrapper.firstElementChild!);
      act(() => { vi.runAllTimers(); });

      // The trigger div should have aria-describedby set
      const triggerDiv = wrapper.firstElementChild as HTMLElement;
      const describedById = triggerDiv.getAttribute('aria-describedby');
      expect(describedById).toBeTruthy();
    });

    it('removes aria-describedby when tooltip is hidden', () => {
      render(
        <ContextualTooltip content="Tooltip content" delay={0}>
          <button>Trigger</button>
        </ContextualTooltip>
      );

      const wrapper = screen.getByText('Trigger').closest('div')!.parentElement!;
      const triggerDiv = wrapper.firstElementChild as HTMLElement;

      // Not hovered initially
      expect(triggerDiv.getAttribute('aria-describedby')).toBeNull();
    });

    it('tooltip element has role="tooltip"', async () => {
      render(
        <ContextualTooltip content="My tooltip text" delay={0}>
          <button>Hover me</button>
        </ContextualTooltip>
      );

      const wrapper = screen.getByText('Hover me').closest('div')!.parentElement!;
      fireEvent.mouseEnter(wrapper.firstElementChild!);
      act(() => { vi.runAllTimers(); });

      const tooltip = document.querySelector('[role="tooltip"]');
      expect(tooltip).toBeTruthy();
    });

    it('aria-describedby on trigger matches tooltip id', async () => {
      render(
        <ContextualTooltip content="Linked tooltip" delay={0}>
          <button>Trigger</button>
        </ContextualTooltip>
      );

      const wrapper = screen.getByText('Trigger').closest('div')!.parentElement!;
      const triggerDiv = wrapper.firstElementChild as HTMLElement;

      fireEvent.mouseEnter(triggerDiv);
      act(() => { vi.runAllTimers(); });

      const describedById = triggerDiv.getAttribute('aria-describedby');
      const tooltipElement = document.getElementById(describedById!);

      expect(tooltipElement).toBeTruthy();
      expect(tooltipElement?.getAttribute('role')).toBe('tooltip');
    });
  });

  describe('hover behaviour', () => {
    it('shows tooltip content on mouse enter (after delay)', async () => {
      render(
        <ContextualTooltip content="Hover text" delay={0}>
          <button>Trigger</button>
        </ContextualTooltip>
      );

      const wrapper = screen.getByText('Trigger').closest('div')!.parentElement!;
      fireEvent.mouseEnter(wrapper.firstElementChild!);
      act(() => { vi.runAllTimers(); });

      expect(screen.getByText('Hover text')).toBeTruthy();
    });

    it('hides tooltip on mouse leave', async () => {
      render(
        <ContextualTooltip content="Hover text" delay={0}>
          <button>Trigger</button>
        </ContextualTooltip>
      );

      const wrapper = screen.getByText('Trigger').closest('div')!.parentElement!;
      fireEvent.mouseEnter(wrapper.firstElementChild!);
      act(() => { vi.runAllTimers(); });

      expect(screen.getByText('Hover text')).toBeTruthy();

      fireEvent.mouseLeave(wrapper.firstElementChild!);

      expect(screen.queryByText('Hover text')).toBeNull();
    });
  });

  describe('placement', () => {
    it('defaults to top placement without error', () => {
      expect(() =>
        render(
          <ContextualTooltip content="Top tooltip">
            <button>T</button>
          </ContextualTooltip>
        )
      ).not.toThrow();
    });

    it('renders with bottom placement without error', () => {
      expect(() =>
        render(
          <ContextualTooltip content="Bottom tooltip" placement="bottom">
            <button>T</button>
          </ContextualTooltip>
        )
      ).not.toThrow();
    });
  });

  // E8pointer: several call sites (e.g. UnifiedWorkflowBuilder's Recipe
  // Configuration TieredSection) wrap an entire, potentially 1000+ px tall
  // section rather than a small icon. Anchoring a 'left'/'right' tooltip to
  // that trigger's exact vertical MIDPOINT floats a fixed-position, high-z
  // bubble deep into the section body — overlapping and intercepting clicks
  // on real controls underneath for the tooltip's whole auto-visible window
  // (Playwright: "element intercepts pointer events"). The anchor must stay
  // capped near the trigger's top edge for tall triggers.
  describe('E8pointer: side-placement anchor does not drift into a tall wrapped section', () => {
    it('caps the right-placement anchor near the top of a very tall trigger', () => {
      render(
        <ContextualTooltip content="Section help" placement="right" delay={0}>
          <div style={{ height: 2000 }}>Tall wrapped section</div>
        </ContextualTooltip>
      );

      const triggerDiv = screen.getByRole('button', { name: 'Show help: Section help' });
      vi.spyOn(triggerDiv, 'getBoundingClientRect').mockReturnValue({
        top: 100, bottom: 2100, left: 50, right: 500, width: 450, height: 2000,
        x: 50, y: 100, toJSON: () => ({}),
      } as DOMRect);

      fireEvent.mouseEnter(triggerDiv);
      act(() => { vi.runAllTimers(); });

      const tooltip = document.querySelector('[role="tooltip"]') as HTMLElement;
      expect(tooltip).toBeTruthy();
      // Naive midpoint anchoring would place this at top(100) + height/2(1000)
      // = 1100 — deep inside the section. Capped anchoring keeps it near the
      // trigger's leading edge instead.
      expect(parseFloat(tooltip.style.top)).toBe(124);
    });

    it('leaves a small icon-sized trigger unaffected (unchanged midpoint behaviour)', () => {
      render(
        <ContextualTooltip content="Icon help" placement="right" delay={0}>
          <span>?</span>
        </ContextualTooltip>
      );

      const triggerDiv = screen.getByRole('button', { name: 'Show help: Icon help' });
      vi.spyOn(triggerDiv, 'getBoundingClientRect').mockReturnValue({
        top: 200, bottom: 224, left: 50, right: 74, width: 24, height: 24,
        x: 50, y: 200, toJSON: () => ({}),
      } as DOMRect);

      fireEvent.mouseEnter(triggerDiv);
      act(() => { vi.runAllTimers(); });

      const tooltip = document.querySelector('[role="tooltip"]') as HTMLElement;
      expect(tooltip).toBeTruthy();
      // height/2 = 12, well under the 24px cap, so behaviour is identical to
      // the pre-fix midpoint anchor.
      expect(parseFloat(tooltip.style.top)).toBe(212);
    });
  });
});
