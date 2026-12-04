/**
 * Partial residuals for the Compare tab.
 * Points are the shared helper's design-matrix rows for the named split.
 */

import { fetchApi } from './client';

export interface PartialResidualPoint {
  x: number;
  partial_residual: number;
  component: number;
}

export interface PartialResidualPanel {
  model_id: string;
  term: string;
  split: string;
  n: number;
  n_available: number;
  sampled: boolean;
  points: PartialResidualPoint[];
  smoother_x: number[];
  smoother_y: number[];
  terms: string[];
  error?: string | null;
}

export interface PartialResidualResponse {
  term: string;
  split: string;
  panels: PartialResidualPanel[];
}

export interface PartialResidualRequest {
  job_id: string;
  model_ids: string[];
  term?: string;
  split?: 'train' | 'test';
}

export function fetchPartialResiduals(
  body: PartialResidualRequest,
): Promise<PartialResidualResponse> {
  return fetchApi<PartialResidualResponse>('/results/partial-residuals', {
    method: 'POST',
    body: JSON.stringify(body),
  });
}
