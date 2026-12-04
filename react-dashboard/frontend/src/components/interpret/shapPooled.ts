/**
 * Pooled-model wording for SHAP cards.
 *
 * A group with no fit of its own (a global fit, or a standard fit on panel
 * data) is explained by the pooled model fitted on every group. The backend
 * flags those responses `pooled`, with `pooled_scope` saying whether the
 * explained rows are the group's own test rows ('group') or every group's
 * rows because the run did not record which group each row belongs to
 * ('all_groups').
 */
export const POOLED_SHAP_LABEL = 'pooled · all groups';

export interface PooledShapFlags {
  pooled?: boolean;
  pooled_scope?: 'group' | 'all_groups' | null;
}

/** One-sentence explanation of where a pooled card's rows come from. */
export function pooledShapNote(
  flags: PooledShapFlags | null | undefined,
  group?: string,
): string | null {
  if (!flags?.pooled) return null;
  if (flags.pooled_scope === 'group' && group) {
    return `${group} has no model of its own: these SHAP values explain ${group}'s test rows with the pooled model fitted on all groups.`;
  }
  return 'This group has no model of its own: these SHAP values explain the pooled model, fitted on all groups, on the test rows of every group.';
}
