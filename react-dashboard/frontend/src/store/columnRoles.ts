/**
 * One column-role story for Data and Explore.
 *
 * Data renders `columnRoles`. Explore used to render the date/outcome/group
 * scalars, and a second pair of selects. Writers can update one side
 * (`setDataConfig`, a config import, an older persisted blob) and leave the
 * other behind. `reconcileColumnRoles` makes the two sides agree:
 * column roles win when both are set, a scalar with no role is promoted
 * into a role, and the scalars are then derived from the roles.
 * Exclusive roles (date, outcome, group) keep a single column.
 */

export type ColumnRoleName = 'outcome' | 'predictor' | 'date' | 'group' | 'id' | 'exclude' | 'vintage';

export type ExclusiveColumnRole = 'date' | 'outcome' | 'group';

export interface ColumnRoleEntry {
  column: string;
  role: ColumnRoleName;
}

export interface ColumnRoleState {
  columnRoles: ColumnRoleEntry[];
  dateColumn: string | null;
  outcomeColumn: string | null;
  groupColumn: string | null;
}

const EXCLUSIVE: ExclusiveColumnRole[] = ['date', 'outcome', 'group'];

function scalarKey(role: ExclusiveColumnRole): keyof Pick<
  ColumnRoleState,
  'dateColumn' | 'outcomeColumn' | 'groupColumn'
> {
  if (role === 'date') return 'dateColumn';
  if (role === 'outcome') return 'outcomeColumn';
  return 'groupColumn';
}

export function resolvedRoles(config: ColumnRoleState): {
  dateColumn: string | null;
  outcomeColumn: string | null;
  groupColumn: string | null;
} {
  const fromRoles = (role: ExclusiveColumnRole): string | null =>
    config.columnRoles.find((entry) => entry.role === role)?.column ?? null;
  return {
    dateColumn: fromRoles('date') ?? config.dateColumn,
    outcomeColumn: fromRoles('outcome') ?? config.outcomeColumn,
    groupColumn: fromRoles('group') ?? config.groupColumn,
  };
}

function sameRoles(a: ColumnRoleEntry[], b: ColumnRoleEntry[]): boolean {
  if (a.length !== b.length) return false;
  return a.every((entry, index) => entry.column === b[index]?.column && entry.role === b[index]?.role);
}

/**
 * Returns the fields to write, or null when `config` is already consistent.
 * A second call on the patched state returns null (safe to subscribe to).
 */
export function reconcileColumnRoles(config: ColumnRoleState): Partial<ColumnRoleState> | null {
  const roles = config.columnRoles.map((entry) => ({ ...entry }));

  for (const role of EXCLUSIVE) {
    let seen = false;
    for (const entry of roles) {
      if (entry.role !== role) continue;
      if (seen) entry.role = 'predictor';
      else seen = true;
    }
  }

  for (const role of EXCLUSIVE) {
    if (roles.some((entry) => entry.role === role)) continue;
    const scalar = config[scalarKey(role)];
    if (!scalar) continue;
    const existing = roles.find((entry) => entry.column === scalar);
    if (existing) {
      // A column that already holds a different exclusive role keeps it.
      // The stray scalar is dropped when scalars are rewritten from roles.
      if (existing.role !== 'date' && existing.role !== 'outcome' && existing.role !== 'group') {
        existing.role = role;
      }
    } else {
      roles.push({ column: scalar, role });
    }
  }

  // Scalars are derived from the role list only. A scalar that names a column
  // already holding a different exclusive role is dropped instead of copied back.
  const next = {
    dateColumn: roles.find((entry) => entry.role === 'date')?.column ?? null,
    outcomeColumn: roles.find((entry) => entry.role === 'outcome')?.column ?? null,
    groupColumn: roles.find((entry) => entry.role === 'group')?.column ?? null,
  };
  const scalarsDiffer =
    next.dateColumn !== config.dateColumn ||
    next.outcomeColumn !== config.outcomeColumn ||
    next.groupColumn !== config.groupColumn;
  if (!scalarsDiffer && sameRoles(roles, config.columnRoles)) return null;

  return {
    columnRoles: roles,
    dateColumn: next.dateColumn,
    outcomeColumn: next.outcomeColumn,
    groupColumn: next.groupColumn,
  };
}

/** Scalars that match a role list. Date, outcome, and group stay exclusive. */
export function scalarsFromRoles(roles: ColumnRoleEntry[]): ColumnRoleState {
  return {
    columnRoles: roles.map((entry) => ({ column: entry.column, role: entry.role })),
    dateColumn: roles.find((entry) => entry.role === 'date')?.column ?? null,
    outcomeColumn: roles.find((entry) => entry.role === 'outcome')?.column ?? null,
    groupColumn: roles.find((entry) => entry.role === 'group')?.column ?? null,
  };
}

/**
 * Carry parent roles onto a filtered dataset.
 * Returns null when the parent has no roles, so the caller may auto-detect.
 * Columns marked exclude are not kept; surviving columns with no role become predictors.
 */
export function inheritColumnRoles(
  parentRoles: ColumnRoleEntry[],
  survivingColumns: string[],
): ColumnRoleEntry[] | null {
  if (parentRoles.length === 0) return null;
  const survive = new Set(survivingColumns);
  const kept: ColumnRoleEntry[] = [];
  const assigned = new Set<string>();
  for (const entry of parentRoles) {
    if (!survive.has(entry.column) || entry.role === 'exclude') continue;
    if (assigned.has(entry.column)) continue;
    kept.push({ column: entry.column, role: entry.role });
    assigned.add(entry.column);
  }
  for (const column of survivingColumns) {
    if (!assigned.has(column)) {
      kept.push({ column, role: 'predictor' });
      assigned.add(column);
    }
  }
  return kept;
}

/** Sidebar label, e.g. "outcome=sales · date=date". */
export function formatSavedRoles(
  roles: Array<{ column: string; role: string }> | null | undefined,
): string {
  if (!roles || roles.length === 0) return '';
  return roles.map((entry) => `${entry.role}=${entry.column}`).join(' · ');
}
