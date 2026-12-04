/**
 * The query string of GET /data/explore/{file_id}/as-of-panels, the request
 * behind the scatter explorer's as-of panels.
 */
export interface AsOfPanelsRequest {
  vintageColumn: string;
  dateColumn: string;
  selection: string;
  /** Series column for the as-of selection. */
  groupColumn?: string | null;
  asOfDate?: string | null;
  /** Group filter: the column and the values to keep. */
  filterColumn?: string | null;
  filterGroups?: string[];
  /** The columns each snapshot's rows carry. The endpoint requires at least one. */
  columns: string[];
}

export function asOfPanelsQuery(request: AsOfPanelsRequest): string {
  const params = new URLSearchParams({
    vintage_column: request.vintageColumn,
    date_column: request.dateColumn,
    as_of_selection: request.selection,
  });
  if (request.groupColumn) params.set('group_column', request.groupColumn);
  if (request.asOfDate) params.set('as_of_date', request.asOfDate);
  if (request.filterColumn && request.filterGroups && request.filterGroups.length > 0) {
    params.set('group_col', request.filterColumn);
    params.set('groups', request.filterGroups.join(','));
  }
  for (const column of request.columns) params.append('columns', column);
  return params.toString();
}
