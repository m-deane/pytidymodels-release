/**
 * Tests for GettingStartedWizard component.
 *
 * Verifies:
 * - Step dots have descriptive aria-labels with title and status (QW-14 fix)
 * - Wizard renders when showWizard is true
 * - Wizard hides when showWizard is false
 * - Navigation between steps
 */

import { describe, it, expect, vi, beforeEach } from 'vitest';
import { render, screen, fireEvent } from '@testing-library/react';
import '@testing-library/jest-dom';

// ---------------------------------------------------------------
// Mock framer-motion
// ---------------------------------------------------------------

vi.mock('framer-motion', () => ({
  motion: {
    div: ({ children, ...props }: React.HTMLAttributes<HTMLDivElement> & { children?: React.ReactNode }) => <div {...props}>{children}</div>,
  },
  AnimatePresence: ({ children }: { children: React.ReactNode }) => <>{children}</>,
}));

// ---------------------------------------------------------------
// Onboarding store mock (stateful)
// ---------------------------------------------------------------

const mockStore = {
  showWizard: true,
  currentStep: 0,
  closeWizard: vi.fn(),
  nextStep: vi.fn(),
  prevStep: vi.fn(),
  setStep: vi.fn(),
};

vi.mock('../../store/onboardingStore', () => ({
  useOnboardingStore: () => mockStore,
  WIZARD_STEPS: [
    { title: 'Welcome', description: 'Introduction to py-tidymodels' },
    { title: 'Upload Data', description: 'Load your dataset' },
    { title: 'Build Recipe', description: 'Define preprocessing steps' },
    { title: 'Select Model', description: 'Choose your model type' },
    { title: 'Execute', description: 'Train and evaluate' },
    { title: 'Explore Results', description: 'Analyze your models' },
  ],
}));

// ---------------------------------------------------------------
// Import component AFTER mocks
// ---------------------------------------------------------------

import { GettingStartedWizard } from '../ui/GettingStartedWizard';

// ---------------------------------------------------------------
// Tests
// ---------------------------------------------------------------

describe('GettingStartedWizard', () => {
  beforeEach(() => {
    mockStore.showWizard = true;
    mockStore.currentStep = 0;
    vi.clearAllMocks();
  });

  describe('visibility', () => {
    it('renders when showWizard is true', () => {
      render(<GettingStartedWizard />);
      // Wizard modal content should be present
      expect(screen.getByLabelText('Close getting started guide')).toBeTruthy();
    });

    it('returns null when showWizard is false', () => {
      mockStore.showWizard = false;
      const { container } = render(<GettingStartedWizard />);
      expect(container.firstChild).toBeNull();
    });
  });

  describe('step dots accessibility (QW-14)', () => {
    it('each step dot has an aria-label with title and status', () => {
      render(<GettingStartedWizard />);

      // First step dot should be "current"
      const welcomeDot = screen.getByLabelText(/Step 1: Welcome \(current\)/i);
      expect(welcomeDot).toBeTruthy();
    });

    it('completed steps have (completed) in aria-label', () => {
      mockStore.currentStep = 2; // On step 3, so steps 1&2 are completed

      render(<GettingStartedWizard />);

      const completedDot = screen.getByLabelText(/Step 1: Welcome \(completed\)/i);
      expect(completedDot).toBeTruthy();

      const anotherCompletedDot = screen.getByLabelText(/Step 2: Upload Data \(completed\)/i);
      expect(anotherCompletedDot).toBeTruthy();
    });

    it('upcoming steps have (upcoming) in aria-label', () => {
      mockStore.currentStep = 0;

      render(<GettingStartedWizard />);

      const upcomingDot = screen.getByLabelText(/Step 2: Upload Data \(upcoming\)/i);
      expect(upcomingDot).toBeTruthy();
    });

    it('current step dot has aria-current="step"', () => {
      render(<GettingStartedWizard />);

      const currentDot = screen.getByLabelText(/Step 1: Welcome \(current\)/i);
      expect(currentDot.getAttribute('aria-current')).toBe('step');
    });

    it('non-current step dots do not have aria-current', () => {
      render(<GettingStartedWizard />);

      const upcomingDot = screen.getByLabelText(/Step 3: Build Recipe \(upcoming\)/i);
      expect(upcomingDot.getAttribute('aria-current')).toBeNull();
    });

    it('renders a dot for every wizard step', () => {
      render(<GettingStartedWizard />);

      // There should be 6 step dots (one per WIZARD_STEPS entry)
      for (let i = 1; i <= 6; i++) {
        // At least one dot with "Step N:" prefix should exist
        const dots = screen.getAllByRole('button');
        const stepDots = dots.filter(btn =>
          btn.getAttribute('aria-label')?.startsWith(`Step ${i}:`)
        );
        expect(stepDots.length).toBeGreaterThan(0);
      }
    });
  });

  describe('close button', () => {
    it('calls closeWizard when close button is clicked', () => {
      render(<GettingStartedWizard />);

      fireEvent.click(screen.getByLabelText('Close getting started guide'));
      expect(mockStore.closeWizard).toHaveBeenCalledTimes(1);
    });
  });

  describe('step dot navigation', () => {
    it('calls setStep when a step dot is clicked', () => {
      render(<GettingStartedWizard />);

      const step2Dot = screen.getByLabelText(/Step 2: Upload Data/i);
      fireEvent.click(step2Dot);

      expect(mockStore.setStep).toHaveBeenCalledWith(1);
    });
  });

  // -------------------------------------------------------------
  // H5 regression (ultra review 2026-06-10, 04 U1): the wizard was
  // undismissable by REAL pointer input. Root cause chain:
  //   1. index.css `button:focus-visible { position: relative }` (0,1,1)
  //      beats Tailwind `.absolute` (0,1,0), so the auto-focused X close
  //      button dropped INTO the panel's flex flow as a full-width row.
  //   2. mousedown on "Skip Tour" moved focus → the X re-anchored → the
  //      panel reflowed ~32px → mouseup landed on the footer DIV → no click
  //      event ever reached the button.
  // The fixes: (a) the close button is anchored via a wrapper div, (b) the
  // global CSS rule excludes positioned elements, (c) the panel is
  // height-capped with internal content scrolling so chrome buttons can
  // never move when focus scrolls a container.
  // -------------------------------------------------------------
  describe('H5: dismissal via real pointer interaction', () => {
    /** Full trusted-pointer event sequence a real mouse press produces. */
    function pointerPress(el: HTMLElement) {
      fireEvent.pointerDown(el, { pointerId: 1, isPrimary: true });
      fireEvent.mouseDown(el, { detail: 1 });
      el.focus();
      fireEvent.pointerUp(el, { pointerId: 1, isPrimary: true });
      fireEvent.mouseUp(el, { detail: 1 });
      fireEvent.click(el, { detail: 1 });
    }

    it('Skip Tour dismisses via the full pointer event sequence', () => {
      render(<GettingStartedWizard />);
      pointerPress(screen.getByText('Skip Tour'));
      expect(mockStore.closeWizard).toHaveBeenCalledTimes(1);
    });

    it('X close dismisses via the full pointer event sequence', () => {
      render(<GettingStartedWizard />);
      pointerPress(screen.getByLabelText('Close getting started guide'));
      expect(mockStore.closeWizard).toHaveBeenCalledTimes(1);
    });

    it('Escape dismisses the wizard (useDialogA11y)', () => {
      render(<GettingStartedWizard />);
      fireEvent.keyDown(document, { key: 'Escape' });
      expect(mockStore.closeWizard).toHaveBeenCalledTimes(1);
    });

    it('close button is anchored via a wrapper div, never positioned itself', () => {
      render(<GettingStartedWizard />);
      const closeBtn = screen.getByLabelText('Close getting started guide');
      // The button itself must NOT carry the `absolute` class — the global
      // `button:focus-visible { position: relative }` rule would unanchor it
      // into the flex flow while focused (the original bug).
      expect(closeBtn.className).not.toMatch(/\babsolute\b/);
      expect(closeBtn.parentElement?.className).toMatch(/\babsolute\b/);
    });

    it('panel is height-capped with the content as the only scroll region', () => {
      render(<GettingStartedWizard />);
      const dialog = screen.getByRole('dialog');
      // Height cap + column layout: chrome (progress/close/footer) can never
      // be pushed outside the viewport, so focusing a footer button can
      // never scroll the outer container and move the button mid-click.
      expect(dialog.className).toMatch(/max-h-\[calc\(100dvh-2rem\)\]/);
      expect(dialog.className).toMatch(/\bflex-col\b/);
      // The step content is the internal scroll region…
      const content = dialog.querySelector('.overflow-y-auto');
      expect(content).not.toBeNull();
      expect(content!.className).toMatch(/\bflex-1\b/);
      // …and the footer (which holds Skip Tour / Next / Get Started) sits
      // OUTSIDE it in non-scrolling chrome.
      const skipBtn = screen.getByText('Skip Tour');
      expect(content!.contains(skipBtn)).toBe(false);
    });

    it('index.css focus-visible rule must not reposition absolute/fixed buttons', async () => {
      // Root-cause lock: the a11y ring rule may only apply
      // `position: relative` to elements that are NOT already positioned.
      const { readFileSync } = await import('node:fs');
      const { resolve } = await import('node:path');
      // vitest runs with cwd = frontend package root.
      const cssPath = resolve(process.cwd(), 'src/index.css');
      const css = readFileSync(cssPath, 'utf-8');

      // Find every rule block that sets `position: relative` and targets
      // button:focus-visible — each selector must exclude .absolute/.fixed.
      const ruleBlocks = css.match(/[^{}]+\{[^}]*\}/g) ?? [];
      const offenders = ruleBlocks.filter((block) => {
        const [selector, body] = block.split('{');
        if (!/position:\s*relative/.test(body)) return false;
        if (!/button[^,{]*:focus-visible/.test(selector)) return false;
        // OK if the focus-visible selectors exclude positioned elements.
        return !selector.includes(':not(.absolute)');
      });
      expect(offenders).toEqual([]);
    });
  });
});
