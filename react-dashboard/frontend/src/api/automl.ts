/**
 * AutoML API Client
 * Handles communication with the AutoML backend endpoints.
 */

import { fetchApi } from './client';

// ============================================
// Types
// ============================================

export interface PresetInfo {
  name: string;
  description: string;
  estimated_time: string;
  n_models: number;
  icon: string;
}

export interface PresetsResponse {
  presets: PresetInfo[];
}

export interface AutoMLBuildRequest {
  file_id: string;
  preset: string;
  outcome: string;
  date_column?: string | null;
  group_column?: string | null;
  as_of?: {
    vintage_column: string;
    as_of_date: string;
    selection: 'latest' | 'exact';
  };
}

export interface LeaderboardEntry {
  rank?: number;
  wflow_id: string;
  metric?: string;
  value?: number;
  mean?: number;
  model?: string;
  [key: string]: unknown;
}

export interface AutoMLBuildResponse {
  job_id: string;
  preset: string;
  n_workflows: number;
  status: string;
  leaderboard: LeaderboardEntry[];
  data_info: Record<string, unknown>;
}

// ============================================
// API Functions
// ============================================

export async function fetchAutoMLPresets(): Promise<PresetsResponse> {
  return fetchApi<PresetsResponse>('/automl/presets');
}

export async function runAutoMLBuild(request: AutoMLBuildRequest): Promise<AutoMLBuildResponse> {
  return fetchApi<AutoMLBuildResponse>('/automl/build', {
    method: 'POST',
    body: JSON.stringify(request),
  });
}

export async function fetchAutoMLStatus(jobId: string): Promise<Record<string, unknown>> {
  return fetchApi<Record<string, unknown>>(`/automl/status/${jobId}`);
}
