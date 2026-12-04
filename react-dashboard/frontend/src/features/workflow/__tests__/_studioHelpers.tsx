/**
 * Shared helpers for the Recipe Studio tests (Ledger redesign, 2026-08).
 *
 * The studio is ONE work surface: the Step Library lives in a palette behind
 * the toolbar's "+ Add step" button, and the outcome/predictor configuration
 * lives behind the formula strip's "Configure ▾" disclosure. Tests that need
 * either surface open it through these helpers instead of assuming it is
 * permanently mounted.
 */
import { fireEvent, screen } from '@testing-library/react';

/** Open the Step Library palette (no-op if it is already open). */
export function openStepLibrary(): HTMLElement {
  const trigger = screen.getByTestId('toolbar-add-step');
  if (trigger.getAttribute('aria-expanded') !== 'true') fireEvent.click(trigger);
  return screen.getByRole('dialog', { name: 'Step library' });
}

/** Close the Step Library palette (no-op if it is already closed). */
export function closeStepLibrary(): void {
  const trigger = screen.getByTestId('toolbar-add-step');
  if (trigger.getAttribute('aria-expanded') === 'true') fireEvent.click(trigger);
}

/** Reveal the RecipeConfigPanel behind the formula strip's Configure ▾. */
export function openConfigure(): void {
  const toggle = screen.getByTestId('recipe-configure-toggle');
  if (toggle.getAttribute('aria-expanded') !== 'true') fireEvent.click(toggle);
}

/** Expand the collapsed Variable shortlist panel (no-op if already open). */
export function openVariableShortlist(): void {
  const toggle = screen.getByTestId('variable-shortlist-toggle');
  if (toggle.getAttribute('aria-expanded') !== 'true') fireEvent.click(toggle);
}
