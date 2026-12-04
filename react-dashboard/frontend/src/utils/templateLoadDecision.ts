/**
 * Decide whether loading a recipe template should require user confirmation.
 *
 * H-P3-4 (2026-04-19 dashboard review) — the previous flow inserted the
 * template steps FIRST and then asked for confirmation, which (a) surprised
 * users and (b) left the newly-inserted steps in place when they clicked
 * Cancel. The rule is now simple:
 *
 *   - confirm === true  → prompt the user before mutating the recipe
 *   - confirm === false → apply the template immediately
 *
 * The template must NEVER be applied before `confirm === true` has been
 * observed by the caller.
 */
export interface TemplateLoadDecision {
  /** If true, show the Replace-Steps confirmation dialog first. */
  confirm: boolean;
  /** Number of existing steps the dialog should report (0 when confirm is false). */
  existingStepCount: number;
}

export function decideTemplateLoad(existingStepCount: number): TemplateLoadDecision {
  const count = Math.max(0, existingStepCount | 0);
  if (count > 0) {
    return { confirm: true, existingStepCount: count };
  }
  return { confirm: false, existingStepCount: 0 };
}
