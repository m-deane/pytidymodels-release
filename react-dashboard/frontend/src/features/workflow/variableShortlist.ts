/**
 * Variable shortlist — the screening → Formula Grid handoff.
 *
 * There is no job-level `columns_to_keep`. This module is the seam between
 * a screen and Formula Grid: keep surviving predictor names (never Intercept,
 * never exact-zero terms), persist them as a named shortlist (edited in the
 * Recipe section's VariableShortlistPanel), and hydrate Formula Grid slots so
 * the user can run combinations of those variables without re-typing them.
 * Model Details' coefficient tables no longer save shortlists.
 *
 * Slot expansion modes (positional Formula Grid, max 6 slots):
 *   - `all-together`   — one formula containing every shortlist variable
 *   - `optional-slots` — each variable is its own include/omit slot (2^n)
 *   - `alternatives`   — one slot, each variable as an alternative (n formulas)
 *
 * When `optional-slots` has more variables than MAX_FORMULA_GRID_SLOTS, the
 * overflow is pinned as always-on predictors so the 6-slot cap is honoured
 * without dropping names.
 *
 * Slot shapes match FormulaGridBuilder's PositionSlot / SlotGroup (kept here
 * so this module never imports the React builder — avoids a cycle).
 */
import { genId } from '../../utils/genId';

export interface ShortlistSlotGroup {
  id: string;
  variables: string[];
}

export interface ShortlistPositionSlot {
  id: string;
  label: string;
  groups: ShortlistSlotGroup[];
  includeNone: boolean;
}

export const MAX_FORMULA_GRID_SLOTS = 6;

export type ShortlistSlotMode = 'all-together' | 'optional-slots' | 'alternatives';

const INTERCEPT_NAMES = new Set([
  'intercept',
  '(intercept)',
  'const',
  'constant',
]);

export function isInterceptTerm(name: string): boolean {
  return INTERCEPT_NAMES.has(name.trim().toLowerCase());
}

export function isExactZeroCoefficient(row: {
  coefficient?: number | null;
  estimate?: number | null;
}): boolean {
  const value = row.coefficient ?? row.estimate;
  return typeof value === 'number' && value === 0;
}

export function coefficientVariableName(row: {
  variable?: string | null;
  term?: string | null;
}): string {
  const raw = row.variable ?? row.term ?? '';
  return String(raw).trim();
}

/**
 * Predictor names a human can shortlist from a coefficients table.
 * Drops Intercept / (Intercept) / const, exact-zero terms, blanks, and
 * duplicates (first occurrence wins).
 */
export function selectableCoefficientVariables(
  rows: ReadonlyArray<{
    variable?: string | null;
    term?: string | null;
    coefficient?: number | null;
    estimate?: number | null;
  }>,
): string[] {
  const names: string[] = [];
  const seen = new Set<string>();
  for (const row of rows) {
    const name = coefficientVariableName(row);
    if (!name || isInterceptTerm(name) || isExactZeroCoefficient(row)) continue;
    if (seen.has(name)) continue;
    seen.add(name);
    names.push(name);
  }
  return names;
}

export interface HydratedShortlistSlots {
  slots: ShortlistPositionSlot[];
  alwaysOn: string[];
  /** Human-readable note when overflow / mode needs explaining. */
  note: string | null;
  formulaCount: number;
}

function makeGroup(variables: string[], idFactory: () => string): ShortlistSlotGroup {
  return { id: idFactory(), variables: [...variables] };
}

function makeSlot(
  label: string,
  groups: ShortlistSlotGroup[],
  includeNone: boolean,
  idFactory: () => string,
): ShortlistPositionSlot {
  return { id: idFactory(), label, groups, includeNone };
}

export function computePositionalFormulaCount(slots: ShortlistPositionSlot[]): number {
  return slots.reduce((product, slot) => {
    const nonEmptyGroups = slot.groups.filter((g) => g.variables.length > 0).length;
    const options = nonEmptyGroups + (slot.includeNone ? 1 : 0);
    return options > 0 ? product * options : product;
  }, 1);
}

/**
 * Trim, drop blanks / intercept names, de-dupe (first occurrence wins).
 */
export function sanitizeShortlistVariables(variables: readonly string[]): string[] {
  const names: string[] = [];
  const seen = new Set<string>();
  for (const raw of variables) {
    const name = String(raw ?? '').trim();
    if (!name || isInterceptTerm(name) || seen.has(name)) continue;
    seen.add(name);
    names.push(name);
  }
  return names;
}

export function formatShortlistLabel(
  shortlist: {
    name: string;
    version?: number;
    stage?: string;
    variables: readonly string[];
  },
  opts?: { includeCount?: boolean },
): string {
  const version = shortlist.version && shortlist.version > 0 ? `v${shortlist.version}` : null;
  const stage = shortlist.stage?.trim() || null;
  const parts = [shortlist.name, version, stage].filter(Boolean);
  const count =
    opts?.includeCount === false
      ? ''
      : ` (${shortlist.variables.length} var${shortlist.variables.length === 1 ? '' : 's'})`;
  return `${parts.join(' · ')}${count}`;
}

export function diffShortlistVariables(
  previous: readonly string[],
  next: readonly string[],
): { added: string[]; removed: string[] } {
  const prevSet = new Set(previous);
  const nextSet = new Set(next);
  return {
    added: next.filter((v) => !prevSet.has(v)),
    removed: previous.filter((v) => !nextSet.has(v)),
  };
}

/**
 * Keep overlapping coefficient selections when the table changes (model
 * switch). If nothing overlaps, fall back to selecting every selectable name.
 */
export function mergeCoefficientSelection(
  previous: readonly string[],
  nextSelectable: readonly string[],
): string[] {
  const allowed = new Set(nextSelectable);
  const keep = previous.filter((v) => allowed.has(v));
  return keep.length > 0 ? keep : [...nextSelectable];
}

export function provenanceFromShortlist(shortlist: {
  id: string;
  familyId?: string;
  version?: number;
  name: string;
  stage?: string;
}): {
  id: string;
  familyId: string;
  version: number;
  name: string;
  stage?: string;
} {
  return {
    id: shortlist.id,
    familyId: shortlist.familyId || shortlist.id,
    version: shortlist.version && shortlist.version > 0 ? shortlist.version : 1,
    name: shortlist.name,
    stage: shortlist.stage,
  };
}

export function formatShortlistProvenance(p: {
  name: string;
  version?: number;
  stage?: string;
}): string {
  const version = p.version && p.version > 0 ? `v${p.version}` : null;
  const stage = p.stage?.trim() || null;
  return [p.name, version, stage].filter(Boolean).join(' · ');
}

export interface ShortlistCompatibility {
  outcomeMismatch: boolean;
  fileMismatch: boolean;
  unknownVariables: string[];
}

/**
 * Dataset/outcome checks when loading a shortlist that is not scoped to a
 * dataset. Unknown names are only reported when `knownColumns` is non-empty
 * (no data uploaded → don't cry wolf).
 */
export function assessShortlistCompatibility(
  shortlist: {
    outcome: string;
    variables: readonly string[];
    source?: { fileId?: string };
  },
  context: {
    outcome?: string | null;
    knownColumns?: readonly string[];
    fileId?: string | null;
  },
): ShortlistCompatibility {
  const currentOutcome = (context.outcome ?? '').trim();
  const savedOutcome = (shortlist.outcome ?? '').trim();
  const outcomeMismatch =
    savedOutcome.length > 0 && currentOutcome.length > 0 && savedOutcome !== currentOutcome;
  const known = new Set(
    (context.knownColumns ?? []).map((c) => String(c).trim()).filter(Boolean),
  );
  const unknownVariables =
    known.size === 0
      ? []
      : shortlist.variables.filter((v) => {
          const name = String(v).trim();
          return name.length > 0 && !known.has(name);
        });
  const fileMismatch = Boolean(
    shortlist.source?.fileId && context.fileId && shortlist.source.fileId !== context.fileId,
  );
  return { outcomeMismatch, fileMismatch, unknownVariables };
}

export function stampFromRecipes(
  recipes?: ReadonlyArray<{
    sourceShortlist?: { id: string; name: string; version?: number; stage?: string };
  }> | null,
): { shortlistId?: string; shortlistLabel?: string } {
  const p = (recipes ?? []).find((r) => r.sourceShortlist)?.sourceShortlist;
  if (!p) return {};
  return { shortlistId: p.id, shortlistLabel: formatShortlistProvenance(p) };
}

export function collectShortlistCandidates(opts: {
  fileColumns?: ReadonlyArray<{ name: string; dtype?: string }>;
  rolePredictors?: readonly string[];
  outcome?: string | null;
  dateColumn?: string | null;
  groupColumn?: string | null;
  bakeNewColumns?: readonly string[];
}): { available: string[]; recipeCreated: string[] } {
  const skip = new Set(
    [opts.outcome, opts.dateColumn, opts.groupColumn]
      .map((v) => (v ?? '').trim())
      .filter(Boolean),
  );
  const fromRoles = (opts.rolePredictors ?? []).filter((n) => n.trim() && !skip.has(n.trim()));
  const fromFile = (opts.fileColumns ?? [])
    .filter((c) => {
      const name = (c.name ?? '').trim();
      if (!name || skip.has(name)) return false;
      if (c.dtype === 'datetime64[ns]') return false;
      return true;
    })
    .map((c) => c.name.trim());
  const available: string[] = [];
  const seen = new Set<string>();
  for (const name of [...fromRoles, ...fromFile]) {
    if (seen.has(name)) continue;
    seen.add(name);
    available.push(name);
  }
  const recipeCreated = sanitizeShortlistVariables(opts.bakeNewColumns ?? []).filter(
    (n) => !skip.has(n) && !seen.has(n),
  );
  return { available, recipeCreated };
}

export interface ShortlistFamily {
  familyId: string;
  name: string;
  versions: Array<{
    id: string;
    familyId: string;
    name: string;
    version: number;
    stage?: string;
    notes?: string;
    savedAt: string;
    outcome: string;
    variables: string[];
    parentId?: string;
  }>;
  latest: ShortlistFamily['versions'][number];
}

export function groupShortlistFamilies<
  T extends {
    id: string;
    familyId?: string;
    name: string;
    version?: number;
    stage?: string;
    notes?: string;
    savedAt: string;
    outcome: string;
    variables: string[];
    parentId?: string;
  },
>(list: readonly T[]): ShortlistFamily[] {
  const byFamily = new Map<string, T[]>();
  for (const item of list) {
    const familyId = item.familyId || item.id;
    const bucket = byFamily.get(familyId) ?? [];
    bucket.push(item);
    byFamily.set(familyId, bucket);
  }
  const families: ShortlistFamily[] = [];
  for (const [familyId, items] of byFamily) {
    const versions = [...items]
      .map((item) => ({
        id: item.id,
        familyId,
        name: item.name,
        version: item.version && item.version > 0 ? item.version : 1,
        stage: item.stage,
        notes: item.notes,
        savedAt: item.savedAt,
        outcome: item.outcome,
        variables: [...item.variables],
        parentId: item.parentId,
      }))
      .sort((a, b) => b.version - a.version || b.savedAt.localeCompare(a.savedAt));
    families.push({
      familyId,
      name: versions[0]?.name ?? 'Shortlist',
      versions,
      latest: versions[0],
    });
  }
  return families.sort((a, b) => b.latest.savedAt.localeCompare(a.latest.savedAt));
}

export function hydrateSlotsFromShortlist(
  variables: readonly string[],
  mode: ShortlistSlotMode,
  idFactory: () => string = genId,
): HydratedShortlistSlots {
  const vars = [...new Set(variables.map((v) => v.trim()).filter((v) => v && !isInterceptTerm(v)))];

  if (vars.length === 0) {
    return {
      slots: [
        makeSlot('Slot 1', [makeGroup([], idFactory)], false, idFactory),
        makeSlot('Slot 2', [makeGroup([], idFactory)], true, idFactory),
      ],
      alwaysOn: [],
      note: 'Shortlist is empty — add variables before generating formulas.',
      formulaCount: 1,
    };
  }

  if (mode === 'all-together') {
    const slots = [makeSlot('Shortlist', [makeGroup(vars, idFactory)], false, idFactory)];
    return {
      slots,
      alwaysOn: [],
      note: `One formula with all ${vars.length} shortlist variable${vars.length === 1 ? '' : 's'}.`,
      formulaCount: computePositionalFormulaCount(slots),
    };
  }

  if (mode === 'alternatives') {
    const slots = [
      makeSlot(
        'Shortlist',
        vars.map((v) => makeGroup([v], idFactory)),
        false,
        idFactory,
      ),
    ];
    return {
      slots,
      alwaysOn: [],
      note: `${vars.length} formula${vars.length === 1 ? '' : 's'} — one per shortlist variable.`,
      formulaCount: computePositionalFormulaCount(slots),
    };
  }

  // optional-slots: each variable is include-or-omit. Cap at 6 slots; extras
  // stay in every formula as always-on so names are never dropped.
  const slotVars = vars.slice(0, MAX_FORMULA_GRID_SLOTS);
  const overflow = vars.slice(MAX_FORMULA_GRID_SLOTS);
  const slots = slotVars.map((v, i) =>
    makeSlot(`Slot ${i + 1}: ${v}`, [makeGroup([v], idFactory)], true, idFactory),
  );
  const formulaCount = computePositionalFormulaCount(slots);
  const overflowNote =
    overflow.length > 0
      ? ` Only ${MAX_FORMULA_GRID_SLOTS} optional slots are available; ${overflow.length} extra variable${overflow.length === 1 ? '' : 's'} (${overflow.join(', ')}) will be included in every formula.`
      : '';
  return {
    slots,
    alwaysOn: overflow,
    note: `Each of ${slotVars.length} variable${slotVars.length === 1 ? '' : 's'} can be included or omitted (${formulaCount} combinations).${overflowNote}`,
    formulaCount,
  };
}
