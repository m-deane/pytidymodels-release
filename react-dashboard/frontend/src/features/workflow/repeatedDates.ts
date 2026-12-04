/**
 * The Data tab's "observation dates repeat" notice.
 *
 * The validate route reports the repeat (category `repeated_dates`) with the
 * group and vintage columns it was given. This module turns that warning into
 * the notice the page shows and the actions that can resolve it: an action is
 * offered only for a control that is still unset.
 */

export const REPEATED_DATES_CATEGORY = 'repeated_dates';

export interface ValidationWarningRow {
  category: string;
  severity: string;
  column: string | null;
  message: string;
  detail: string | null;
}

export type RepeatedDatesAction = 'group' | 'vintage';

export interface RepeatedDatesNotice {
  message: string;
  detail: string | null;
  actions: RepeatedDatesAction[];
}

export const REPEATED_DATES_ACTION_LABELS: Record<RepeatedDatesAction, string> = {
  group: 'Set a group column',
  vintage: 'Set a vintage column',
};

/** Ids of the controls the actions move focus to. */
export const REPEATED_DATES_ACTION_TARGETS: Record<RepeatedDatesAction, string> = {
  group: 'data-group-column',
  vintage: 'as-of-vintage-column',
};

export function repeatedDatesNotice(
  warnings: ValidationWarningRow[],
  chosen: { groupColumn: string | null | undefined; vintageColumn: string | null | undefined },
): RepeatedDatesNotice | null {
  const warning = warnings.find((row) => row.category === REPEATED_DATES_CATEGORY);
  if (!warning) return null;
  const actions: RepeatedDatesAction[] = [];
  if (!chosen.groupColumn) actions.push('group');
  if (!chosen.vintageColumn) actions.push('vintage');
  return { message: warning.message, detail: warning.detail, actions };
}

/** Every validation warning except the repeated-dates one, which has its own notice. */
export function withoutRepeatedDates<T extends { category: string }>(warnings: T[]): T[] {
  return warnings.filter((row) => row.category !== REPEATED_DATES_CATEGORY);
}
