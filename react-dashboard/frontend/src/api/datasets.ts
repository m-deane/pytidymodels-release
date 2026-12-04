/**
 * Datasets API Client
 * Handles persistent dataset management: list, save, load, and delete saved datasets.
 */

import { fetchApi } from './client.ts';

// ============================================
// Types
// ============================================

export interface SavedDataset {
  file_id: string;
  name: string;
  original_filename: string;
  saved_at: string;
  rows: number;
  columns: number;
  column_names: string[];
  file_size_bytes: number;
  column_roles?: Array<{ column: string; role: string }> | null;
}

// The load endpoint returns the same shape as the upload endpoint
export interface LoadDatasetResponse {
  file_id: string;
  filename: string;
  rows: number;
  columns: Array<{
    name: string;
    dtype: string;
    nullable: boolean;
    unique_count: number;
    sample_values: unknown[];
    suggested_role: string | null;
  }>;
  preview: Record<string, unknown>[];
  column_roles?: Array<{ column: string; role: string }> | null;
}

// ============================================
// API Functions
// ============================================

export async function listSavedDatasets(): Promise<SavedDataset[]> {
  return fetchApi<SavedDataset[]>('/data/datasets');
}

export async function saveDataset(
  fileId: string,
  name?: string,
  options?: { columnRoles?: Array<{ column: string; role: string }>; saveAs?: boolean },
): Promise<SavedDataset> {
  const body: Record<string, unknown> = { file_id: fileId, name };
  if (options?.saveAs) body.save_as = true;
  if (options?.columnRoles) body.column_roles = options.columnRoles;
  return fetchApi<SavedDataset>('/data/datasets/save', {
    method: 'POST',
    body: JSON.stringify(body),
  });
}

export async function deriveDataset(body: {
  file_id: string;
  drop_columns: string[];
  group_column?: string | null;
  drop_groups: string[];
}): Promise<LoadDatasetResponse> {
  return fetchApi<LoadDatasetResponse>('/data/datasets/derive', {
    method: 'POST',
    body: JSON.stringify(body),
  });
}

export async function deleteSavedDataset(fileId: string, deleteData = false): Promise<void> {
  await fetchApi<Record<string, unknown>>(`/data/datasets/${fileId}?delete_data=${deleteData}`, {
    method: 'DELETE',
  });
}

export async function loadSavedDataset(fileId: string): Promise<LoadDatasetResponse> {
  return fetchApi<LoadDatasetResponse>(`/data/datasets/${fileId}/load`, {
    method: 'POST',
  });
}
