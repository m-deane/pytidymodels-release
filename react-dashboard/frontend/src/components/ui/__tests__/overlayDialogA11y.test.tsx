/**
 * Hand-rolled overlay dialog semantics (UI redesign Phase 4 #6 / doc 04 §1.7).
 *
 * The wizard / config / shortcuts / filter-drawer overlays were routed through
 * the shared useDialogA11y hook. This asserts the resulting dialog contract on
 * the GettingStartedWizard (a self-contained, store-driven overlay): it renders
 * role="dialog" + aria-modal, is labelled by its title heading, and closes on
 * Escape. framer-motion is NOT mocked here so the real ref/animation path runs.
 */
import { describe, it, expect, beforeEach, afterEach, vi } from 'vitest';
import { render, screen, fireEvent, act } from '@testing-library/react';
import '@testing-library/jest-dom';
import { GettingStartedWizard } from '../GettingStartedWizard';
import { useOnboardingStore } from '../../../store/onboardingStore';

describe('overlay dialog a11y — GettingStartedWizard', () => {
  beforeEach(() => {
    vi.useFakeTimers();
    act(() => {
      useOnboardingStore.setState({ showWizard: true, currentStep: 0 });
    });
  });

  afterEach(() => {
    act(() => {
      useOnboardingStore.setState({ showWizard: false });
    });
    vi.useRealTimers();
  });

  it('is a labelled modal dialog', () => {
    render(<GettingStartedWizard />);
    const dialog = screen.getByRole('dialog');
    expect(dialog).toHaveAttribute('aria-modal', 'true');
    expect(dialog).toHaveAttribute('aria-labelledby', 'wizard-title');
    // The title heading the dialog points at exists and is an <h2>.
    const title = document.getElementById('wizard-title');
    expect(title).not.toBeNull();
    expect(title?.tagName.toLowerCase()).toBe('h2');
  });

  it('closes on Escape (routed through useDialogA11y)', () => {
    render(<GettingStartedWizard />);
    expect(screen.getByRole('dialog')).toBeInTheDocument();
    fireEvent.keyDown(document, { key: 'Escape' });
    act(() => {
      vi.advanceTimersByTime(10);
    });
    expect(useOnboardingStore.getState().showWizard).toBe(false);
  });
});
