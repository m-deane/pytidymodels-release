/**
 * SHAP over time for the Compare tab.
 * Points are mean |SHAP| on the named split only.
 */

import { ApiError, fetchApi } from './client';

export interface ShapTemporalPoint {
  model_id: string;
  feature: string;
  period: string;
  mean_abs_shap: number;
  n: number;
}

export interface ShapTemporalResponse {
  split: string;
  period: string;
  n_rows: number;
  n_available: number;
  sampled: boolean;
  features: string[];
  points: ShapTemporalPoint[];
}

export interface ShapTemporalRequest {
  job_id: string;
  model_ids: string[];
  split?: 'train' | 'test';
  period?: 'observation' | 'day' | 'week' | 'month' | 'quarter' | 'year';
  features?: string[];
  date_column?: string;
}

export const RESAMPLE_IMPORTANCE_HINT = 'Use resample importance instead.';

export async function fetchShapTemporal(
  request: ShapTemporalRequest,
): Promise<ShapTemporalResponse> {
  try {
    return await fetchApi<ShapTemporalResponse>('/results/shap-temporal', {
      method: 'POST',
      body: JSON.stringify(request),
    });
  } catch (err) {
    if (err instanceof ApiError && typeof err.message !== 'string') {
      throw new ApiError(err.status, 'SHAP over time is unavailable');
    }
    throw err;
  }
}
