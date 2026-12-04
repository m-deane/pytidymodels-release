/**
 * Loading every output row of a stored run.
 *
 * `GET /results/{job}/outputs` returns at most `limit` rows (the route caps it
 * at 500,000) from `offset`, and reports the run's row count as `total`. One
 * request is therefore not the whole run: a run with more rows than the cap
 * used to load cut short, with the models at the tail missing rows and their
 * train metrics recomputed from what arrived. `loadAllOutputs` pages until
 * `total` rows are in hand and refuses to return a partial run.
 */

/** The most rows the outputs route returns in one response. */
export const OUTPUTS_PAGE_LIMIT = 500000;

/** One response of the outputs route. A bare array is the oldest shape. */
export type OutputsPage<Row> = { data?: Row[]; total?: number | null } | Row[];

/** A run whose later pages could not be fetched. It is never shown in part. */
export class IncompleteOutputsError extends Error {
  readonly loaded: number;
  readonly total: number;

  constructor(loaded: number, total: number, cause: unknown) {
    const reason = cause instanceof Error && cause.message ? cause.message : String(cause);
    super(
      `Only ${loaded.toLocaleString('en-US')} of ${total.toLocaleString('en-US')} output rows could be loaded ` +
        `(${reason}). The run was not opened because it would be incomplete; try again.`,
    );
    this.name = 'IncompleteOutputsError';
    this.loaded = loaded;
    this.total = total;
  }
}

export interface LoadAllOutputsOptions {
  /** Rows asked for per request. Defaults to the route's cap. */
  pageSize?: number;
  /** Tries per page after the first page. Defaults to 3. */
  attempts?: number;
  /** Wait before the second try; doubled for each later one. Defaults to 500 ms. */
  retryDelayMs?: number;
}

const wait = (ms: number) => (ms > 0 ? new Promise<void>((resolve) => setTimeout(resolve, ms)) : Promise.resolve());

function rowsOf<Row>(page: OutputsPage<Row>): Row[] {
  if (Array.isArray(page)) return page;
  return Array.isArray(page?.data) ? page.data : [];
}

function totalOf<Row>(page: OutputsPage<Row>): number | null {
  if (Array.isArray(page)) return null;
  const total = page?.total;
  return typeof total === 'number' && Number.isFinite(total) ? total : null;
}

/**
 * Every output row of a run, fetched page by page.
 *
 * `fetchPage(offset, limit)` performs one request. A failure of the first
 * page is thrown as it is, so the caller keeps its own handling of a missing
 * or unreachable run. A later page is tried `attempts` times; if it still
 * fails, or the server sends no rows before `total` is reached, an
 * `IncompleteOutputsError` is thrown and no rows are returned.
 *
 * A response without `total` (a server older than paging) is taken as the
 * whole run, as it was before.
 */
export async function loadAllOutputs<Row>(
  fetchPage: (offset: number, limit: number) => Promise<OutputsPage<Row>>,
  options: LoadAllOutputsOptions = {},
): Promise<Row[]> {
  const pageSize = options.pageSize ?? OUTPUTS_PAGE_LIMIT;
  const attempts = Math.max(1, options.attempts ?? 3);
  const retryDelayMs = options.retryDelayMs ?? 500;

  const first = await fetchPage(0, pageSize);
  const total = totalOf(first);
  const firstRows = rowsOf(first);
  if (total === null || firstRows.length >= total) return firstRows;

  const rows = firstRows.slice();
  while (rows.length < total) {
    let page: Row[] | null = null;
    let lastError: unknown = new Error('the server sent no more rows');
    for (let attempt = 0; attempt < attempts && page === null; attempt += 1) {
      if (attempt > 0) await wait(retryDelayMs * 2 ** (attempt - 1));
      try {
        const next = rowsOf(await fetchPage(rows.length, pageSize));
        // An empty page before the end would loop for ever; it counts as a failed try.
        if (next.length > 0) page = next;
        else lastError = new Error('the server sent no more rows');
      } catch (error) {
        lastError = error;
      }
    }
    if (page === null) throw new IncompleteOutputsError(rows.length, total, lastError);
    for (const row of page) rows.push(row);
  }
  return rows;
}
