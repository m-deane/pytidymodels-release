/**
 * Which fits a report tile describes, and how it says so.
 *
 * A run has one fit per (model, group). Two kinds of tile read them:
 *  - tiles that list fits (metric tables, bar chart, heatmap, coefficients
 *    table) show every fit left by the filters and name its group;
 *  - tiles that describe one fit or rank models (forecast, residual charts,
 *    cards, model summary, podium) work inside one group. With several groups
 *    left they use the first one in the group selector's order and print which
 *    one, so no number is shown without its group.
 */
import { isUngroupedLabel, POOLED_COEFFICIENTS_LABEL } from '../../features/dashboard/modelDetailsHelpers';

/** Rows shown by a results table before it is cut. */
export const MAX_TABLE_ROWS = 200;
/** Models on the x axis of the model bar chart. */
export const MAX_CHART_MODELS = 20;
/** Group series in the model bar chart. */
export const MAX_CHART_GROUPS = 12;
/** Fits (rows) in the metric heatmap. */
export const MAX_HEATMAP_FITS = 40;
/** Fits (bar clusters) in the grouped metric comparison. */
export const MAX_GROUPED_COMPARISON_FITS = 12;

/** Label of a fit that covers every group of a grouped run. */
export const POOLED_GROUP_LABEL = POOLED_COEFFICIENTS_LABEL;

interface Identified {
  model_id: string;
  model?: string | null;
}

interface Grouped {
  group?: string | null;
}

export interface ReportScope {
  /** The rows left by the filters carry at least one real group. */
  grouped: boolean;
  /** Real groups left by the filters, in the group selector's order. */
  groups: string[];
  /** The group single-fit and ranking tiles describe; null on an ungrouped run. */
  group: string | null;
  /** "Algeria · 1 of 3 groups", "Denmark", or null on an ungrouped run. */
  groupNote: string | null;
}

/**
 * Display name per model id: the model's name while that name belongs to one
 * id, otherwise the id (two recipes with the same model type share a name).
 */
export function modelLabeller(rows: Identified[]): (modelId: string) => string {
  const idsByName = new Map<string, Set<string>>();
  const nameById = new Map<string, string>();
  for (const row of rows) {
    if (!row.model_id) continue;
    const name = row.model || row.model_id;
    if (!nameById.has(row.model_id)) nameById.set(row.model_id, name);
    const ids = idsByName.get(name) ?? new Set<string>();
    ids.add(row.model_id);
    idsByName.set(name, ids);
  }
  return (modelId) => {
    const name = nameById.get(modelId);
    if (!name) return modelId;
    return (idsByName.get(name)?.size ?? 0) > 1 ? modelId : name;
  };
}

/** The groups left by the filters and the one single-fit tiles describe. */
export function resolveScope(stats: Grouped[], outputs: Grouped[], groupOrder: string[] = []): ReportScope {
  const present = new Set<string>();
  for (const row of stats) if (!isUngroupedLabel(row.group)) present.add(String(row.group));
  for (const row of outputs) if (!isUngroupedLabel(row.group)) present.add(String(row.group));
  const ordered = groupOrder.filter((g) => present.has(g));
  const rest = [...present].filter((g) => !ordered.includes(g));
  const groups = [...ordered, ...rest];
  const group = groups[0] ?? null;
  let groupNote: string | null = null;
  if (group !== null) {
    groupNote = groups.length > 1 ? `${group} · 1 of ${groups.length} groups` : group;
  }
  return { grouped: groups.length > 0, groups, group, groupNote };
}

/**
 * The rows of the scope's group. A fit that covers every group (pooled rows)
 * stands in when the group has no rows of its own.
 */
export function rowsInScopeGroup<Row extends Grouped>(rows: Row[], scope: ReportScope): Row[] {
  if (scope.group === null) return rows;
  const own = rows.filter((row) => String(row.group) === scope.group);
  if (own.length > 0) return own;
  return rows.filter((row) => isUngroupedLabel(row.group));
}

/** Distinct model ids, in row order. */
export function modelIdsIn(rows: Identified[]): string[] {
  const seen = new Set<string>();
  for (const row of rows) if (row.model_id) seen.add(row.model_id);
  return [...seen];
}

/** "linear_reg · 1 of 2 models · Algeria · 1 of 3 groups" for a single-fit tile. */
export function fitNote(scope: ReportScope, modelLabel: string | null, modelCount: number): string | null {
  const parts: string[] = [];
  if (modelLabel) parts.push(modelCount > 1 ? `${modelLabel} · 1 of ${modelCount} models` : modelLabel);
  if (scope.groupNote) parts.push(scope.groupNote);
  return parts.length > 0 ? parts.join(' · ') : null;
}

/** Group cell or series name of a fit: its group, or the pooled label on a grouped run. */
export function groupLabel(group: string | null | undefined): string {
  return isUngroupedLabel(group) ? POOLED_GROUP_LABEL : String(group);
}

/** "linear_reg · Algeria" when the group has to be told apart, else "linear_reg". */
export function fitLabel(modelLabel: string, group: string | null | undefined, showGroup: boolean): string {
  return showGroup ? `${modelLabel} · ${groupLabel(group)}` : modelLabel;
}

/** "Showing first 200 of 640 fits", or null when nothing was cut. */
export function cutNote(shown: number, total: number, noun: string): string | null {
  if (shown >= total) return null;
  return `Showing first ${shown} of ${total} ${noun}`;
}
