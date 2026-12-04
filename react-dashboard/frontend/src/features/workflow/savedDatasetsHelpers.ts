/**
 * Pure helpers for the Saved Datasets sidebar. Extracted so the filter
 * logic stays unit-testable without mounting the React tree.
 */

export interface FilterableDataset {
  file_id: string;
  name: string;
  /** Original filename is searched too when present. */
  original_filename?: string;
}

/**
 * Case-insensitive substring filter over a dataset list. Empty / whitespace
 * queries return the original list.
 */
export function filterDatasets<T extends FilterableDataset>(
  datasets: T[],
  query: string,
): T[] {
  const q = (query ?? '').trim().toLowerCase();
  if (!q) return datasets;
  return datasets.filter((d) => {
    const haystack = [
      d.name ?? '',
      d.original_filename ?? '',
      d.file_id ?? '',
    ]
      .join(' ')
      .toLowerCase();
    return haystack.includes(q);
  });
}
