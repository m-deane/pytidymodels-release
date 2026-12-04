/**
 * Layout class contracts for the Data tab, kept here so they can be tested:
 * column and dataset names are shown in full (wrapped), never cut to an
 * ellipsis that makes look-alike names identical.
 */

/**
 * One row of "Advanced: All Column Roles". A narrow card (a phone, or a 2-up
 * cell) stacks the name above its role select; a wide card puts them side by
 * side.
 */
export const COLUMN_ROLE_ROW_CLASS =
  'shell-hit flex flex-col gap-1 @min-[720px]:grid @min-[720px]:grid-cols-[minmax(0,1fr)_10rem] @min-[720px]:items-center @min-[720px]:gap-3';

/** The column name in that row: wraps anywhere, so the whole name is readable. */
export const COLUMN_ROLE_NAME_CLASS =
  'min-w-0 text-xs text-[var(--text-secondary)] font-mono leading-tight [overflow-wrap:anywhere]';

/** A saved dataset's name: wraps, so files that share a prefix stay distinguishable. */
export const SAVED_DATASET_NAME_CLASS =
  'block text-sm font-medium text-[var(--text-primary)] [overflow-wrap:anywhere]';

/**
 * The Data tab's two columns. With no file loaded the right-hand preview is
 * empty, so the left column (upload and the dataset library) takes more of
 * the row; once a file is loaded it returns to the narrow rail.
 */
export function dataTabColumnsClass(hasFile: boolean): string {
  return hasFile
    ? 'landscape:min-[1024px]:grid-cols-[280px_minmax(0,1fr)]'
    : 'landscape:min-[1024px]:grid-cols-[minmax(0,440px)_minmax(0,1fr)]';
}
