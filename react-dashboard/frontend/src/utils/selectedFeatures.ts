/**
 * R-X03 helpers: flatten the recipe-selection rollup for a dashboard model.
 *
 * Backend shape is `{ wflow_id: { stepKey: columns[] } }` for a single fit, or
 * `{ wflow_id: { group: { stepKey: columns[] } } }` for nested/grouped fits.
 */

export type SelectedFeaturesRollup = Record<
  string,
  Record<string, string[] | Record<string, string[]>>
>;

function isStringList(value: unknown): value is string[] {
  return Array.isArray(value) && value.every((item) => typeof item === 'string');
}

function isNestedGroupMap(
  value: Record<string, unknown>
): value is Record<string, Record<string, string[]>> {
  const first = Object.values(value)[0];
  return first !== undefined && typeof first === 'object' && first !== null && !Array.isArray(first);
}

/** Unique column names retained by selection steps for one workflow (+ optional group). */
export function flattenSelectedFeatures(
  rollup: SelectedFeaturesRollup | Record<string, unknown> | undefined,
  wflowId?: string,
  group?: string
): string[] {
  if (!rollup || typeof rollup !== 'object') return [];

  const keys = Object.keys(rollup);
  if (keys.length === 0) return [];

  const wfEntry =
    (wflowId && rollup[wflowId] !== undefined ? rollup[wflowId] : undefined) ?? rollup[keys[0]];
  if (!wfEntry || typeof wfEntry !== 'object') return [];

  let stepMap: Record<string, unknown> = wfEntry as Record<string, unknown>;
  if (isNestedGroupMap(stepMap)) {
    const grouped = stepMap as Record<string, Record<string, unknown>>;
    if (group && grouped[group]) {
      stepMap = grouped[group];
    } else {
      const firstGroup = Object.values(grouped)[0];
      stepMap = (firstGroup as Record<string, unknown>) || {};
    }
  }

  const names = new Set<string>();
  for (const cols of Object.values(stepMap)) {
    if (isStringList(cols)) {
      cols.forEach((col) => names.add(col));
    }
  }
  return [...names];
}

export function selectedFeaturesNonEmpty(
  rollup: SelectedFeaturesRollup | Record<string, unknown> | undefined
): boolean {
  if (!rollup) return false;
  return Object.keys(rollup).length > 0;
}
