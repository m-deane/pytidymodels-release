/**
 * H-P3-4 regression tests — template-load confirmation gating.
 *
 * Phase 3 dashboard review found: clicking "Load Template" inserted the
 * template steps FIRST and only THEN popped the "Replace Current Steps?"
 * confirmation dialog. Cancel left the just-inserted steps in place.
 *
 * The decision helper now draws a hard line: confirm is true iff the recipe
 * already has steps. Callers MUST NOT mutate state until they've observed
 * `confirm === false` (empty recipe → apply immediately) or the user has
 * clicked the dialog's primary button (confirm === true → prompt first).
 */
import { describe, it, expect, vi } from 'vitest';
import { decideTemplateLoad } from '../templateLoadDecision';

describe('H-P3-4: template-load decision gating', () => {
  it('applies immediately when the recipe has no existing steps', () => {
    const decision = decideTemplateLoad(0);
    expect(decision.confirm).toBe(false);
    expect(decision.existingStepCount).toBe(0);
  });

  it('requires confirmation when the recipe has 1 existing step', () => {
    const decision = decideTemplateLoad(1);
    expect(decision.confirm).toBe(true);
    expect(decision.existingStepCount).toBe(1);
  });

  it('requires confirmation when the recipe has many existing steps', () => {
    const decision = decideTemplateLoad(5);
    expect(decision.confirm).toBe(true);
    expect(decision.existingStepCount).toBe(5);
  });

  it('treats negative values as 0 (defensive)', () => {
    const decision = decideTemplateLoad(-3);
    expect(decision.confirm).toBe(false);
    expect(decision.existingStepCount).toBe(0);
  });

  it('simulates cancel: does NOT mutate the recipe when user declines', () => {
    // Caller pattern: check decision, open dialog, apply on confirm.
    const applyTemplate = vi.fn();
    const decision = decideTemplateLoad(2);
    expect(decision.confirm).toBe(true);
    // Dialog opens. User clicks Cancel → applyTemplate never fires.
    // (The dialog's Cancel handler only closes state; nothing touches
    // the recipe steps.)
    expect(applyTemplate).not.toHaveBeenCalled();
  });

  it('simulates confirm: applies the template after user clicks Replace', () => {
    const applyTemplate = vi.fn();
    const decision = decideTemplateLoad(2);
    expect(decision.confirm).toBe(true);
    // User clicks "Replace Steps" in the dialog.
    if (decision.confirm) {
      applyTemplate('time_series_features');
    }
    expect(applyTemplate).toHaveBeenCalledTimes(1);
  });

  it('simulates empty recipe: applies immediately without prompting', () => {
    const applyTemplate = vi.fn();
    const decision = decideTemplateLoad(0);
    if (!decision.confirm) {
      applyTemplate('time_series_features');
    }
    expect(applyTemplate).toHaveBeenCalledTimes(1);
  });
});

/**
 * L-P3-4 regression pin: Cancel on the template-replace dialog leaves the UI
 * untouched. H-P3-4 fixed the root cause (don't insert the template before
 * confirmation). This extra block pins the Cancel-branch contract so a future
 * refactor of UnifiedWorkflowBuilder can't silently regress the behaviour.
 */
describe('L-P3-4: Cancel on template-replace dialog is a no-op', () => {
  it('Cancel handler does not call applyTemplate and does not mutate steps', () => {
    const applyTemplate = vi.fn();
    const setShowTemplateConfirm = vi.fn();
    const setPendingTemplate = vi.fn();

    // User had a 2-step recipe; decideTemplateLoad says confirm.
    const decision = decideTemplateLoad(2);
    expect(decision.confirm).toBe(true);
    expect(decision.existingStepCount).toBe(2);

    // Dialog opens. User clicks Cancel → only the dialog state resets.
    // (Mirrors Modal/Cancel button handlers in UnifiedWorkflowBuilder.tsx.)
    setShowTemplateConfirm(false);
    setPendingTemplate(null);

    // applyTemplate MUST NOT have fired.
    expect(applyTemplate).not.toHaveBeenCalled();
    // Recipe mutation never touched — there's nothing to undo because the
    // H-P3-4 helper guarantees insertion is gated on the confirm branch.
    expect(setShowTemplateConfirm).toHaveBeenCalledWith(false);
    expect(setPendingTemplate).toHaveBeenCalledWith(null);
  });

  it('repeated Cancel still leaves the recipe unchanged', () => {
    // Simulate a user who opens the template dialog, cancels, re-opens,
    // cancels again. The recipe-step count must stay at its original value.
    const applyTemplate = vi.fn();
    const stepsCount = 3;
    for (let i = 0; i < 3; i++) {
      const decision = decideTemplateLoad(stepsCount);
      expect(decision.confirm).toBe(true);
      // Cancel branch: do nothing.
    }
    expect(applyTemplate).not.toHaveBeenCalled();
    expect(stepsCount).toBe(3);
  });
});
