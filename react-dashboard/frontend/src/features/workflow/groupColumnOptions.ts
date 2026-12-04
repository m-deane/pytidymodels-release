/**
 * Options for the Data tab's Grouping Column select.
 *
 * Every column the select offered before is still offered. Columns that look
 * like real series keys come first; a column that is unlikely to be one (the
 * target, a date, the as-of column, continuous values, or a different value on
 * every row) follows, with the reason in its label, so picking it is a
 * deliberate choice and not an accident.
 */

export interface GroupCandidateColumn {
  name: string;
  dtype: string;
  uniqueCount: number;
}

export interface GroupOptionContext {
  outcomeColumn?: string | null;
  dateColumn?: string | null;
  vintageColumn?: string | null;
  /** Rows the distinct counts were taken over. */
  rowCount?: number | null;
}

export interface GroupColumnOption {
  value: string;
  label: string;
  /** Why the column is unlikely to be a grouping column; absent when it is a likely one. */
  unlikelyReason?: string;
}

/** The select's candidate rule: text columns, and any column with 2 to 50 distinct values. */
export function isGroupCandidate(column: GroupCandidateColumn): boolean {
  return column.dtype === 'object' || (column.uniqueCount <= 50 && column.uniqueCount > 1);
}

/** Why a column is unlikely to be a grouping column, or null when it is a likely one. */
export function unlikelyGroupReason(
  column: GroupCandidateColumn,
  context: GroupOptionContext = {},
): string | null {
  if (context.outcomeColumn && column.name === context.outcomeColumn) return 'the target';
  if (context.dateColumn && column.name === context.dateColumn) return 'the date column';
  if (context.vintageColumn && column.name === context.vintageColumn) return 'the as-of column';
  if (column.dtype.startsWith('datetime')) return 'a date';
  if (
    typeof context.rowCount === 'number' &&
    context.rowCount > 1 &&
    column.uniqueCount >= context.rowCount
  ) {
    return 'a different value on every row';
  }
  if (column.dtype.startsWith('float')) return 'continuous values';
  return null;
}

/** Likely grouping columns first, then the unlikely ones with their reason; nothing is left out. */
export function buildGroupColumnOptions(
  columns: ReadonlyArray<GroupCandidateColumn>,
  context: GroupOptionContext = {},
): GroupColumnOption[] {
  const likely: GroupColumnOption[] = [];
  const unlikely: GroupColumnOption[] = [];
  for (const column of columns) {
    if (!isGroupCandidate(column)) continue;
    const groups = `${column.uniqueCount.toLocaleString()} group${column.uniqueCount === 1 ? '' : 's'}`;
    const reason = unlikelyGroupReason(column, context);
    if (reason) {
      unlikely.push({
        value: column.name,
        label: `${column.name} (${groups}) · unlikely: ${reason}`,
        unlikelyReason: reason,
      });
    } else {
      likely.push({ value: column.name, label: `${column.name} (${groups})` });
    }
  }
  return [...likely, ...unlikely];
}
