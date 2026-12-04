/**
 * Bundled example datasets: the server's listing (GET /data/sample-datasets)
 * and the call that registers one as a dataset (POST /data/samples/{name}/load).
 * Shared by the Data tab and the Feature Selection dataset picker.
 */

import { API_BASE_URL, apiFetch, fetchApi } from '../../api/client';
import type { LoadDatasetResponse } from '../../api/datasets';
import type { SampleRoleHints } from '../../store/workflowStore';
import type { SampleDatasetInfo } from '../../utils/csvParser';

/** Roles a bundled dataset declares for itself in the server's listing. */
export type ExampleRoleHints = SampleRoleHints;

/** One entry of the Example Datasets list. */
export type ExampleDataset = SampleDatasetInfo & { roles?: ExampleRoleHints };

const EXAMPLE_DIFFICULTIES: ReadonlyArray<SampleDatasetInfo['difficulty']> = [
  'beginner',
  'intermediate',
  'advanced',
];

/**
 * Entries of GET /data/sample-datasets as Example Datasets entries, or null
 * when the answer is not a non-empty listing of that shape.
 */
export function readExampleListing(body: unknown): ExampleDataset[] | null {
  if (!Array.isArray(body) || body.length === 0) return null;
  const entries: ExampleDataset[] = [];
  for (const row of body as Array<Record<string, unknown>>) {
    if (
      !row ||
      typeof row.name !== 'string' ||
      typeof row.description !== 'string' ||
      typeof row.rows !== 'number' ||
      typeof row.columns !== 'number' ||
      typeof row.default_outcome !== 'string'
    ) {
      return null;
    }
    const difficulty = EXAMPLE_DIFFICULTIES.find((d) => d === row.difficulty) ?? 'intermediate';
    entries.push({
      name: `${row.name}.csv`,
      description: row.description,
      rows: row.rows,
      columns: row.columns,
      hasGroups: row.has_groups === true,
      difficulty,
      useCase: typeof row.use_case === 'string' ? row.use_case : '',
      roles: {
        outcome: row.default_outcome,
        date: typeof row.default_date === 'string' ? row.default_date : null,
        group: typeof row.default_group === 'string' ? row.default_group : null,
      },
    });
  }
  return entries;
}

/** The server's example listing, or null when it cannot be read. */
export async function fetchExampleListing(): Promise<ExampleDataset[] | null> {
  const response = await apiFetch(`${API_BASE_URL}/data/sample-datasets`);
  if (!response.ok) return null;
  return readExampleListing(await response.json());
}

/** Server name of an example entry: its listing name without the file extension. */
export function exampleServerName(name: string): string {
  return name.replace(/\.(csv|parquet)$/i, '');
}

/** Endpoint (under the API base) that registers a bundled example as a dataset. */
export function exampleLoadPath(name: string): string {
  return `/data/samples/${exampleServerName(name)}/load`;
}

/** Register a bundled example on the server and return its file id and columns. */
export async function loadExampleDataset(name: string): Promise<LoadDatasetResponse> {
  return fetchApi<LoadDatasetResponse>(exampleLoadPath(name), { method: 'POST' });
}
