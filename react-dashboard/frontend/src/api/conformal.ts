/**
 * Conformal Prediction API Client
 * Handles conformal prediction intervals and uncertainty quantification
 */

import type {
  ConformalRequest,
  CompareConformalRequest,
  ConformalMethod,
  ConformalResult,
  ConformalComparisonResult,
} from '../types';
import { fetchApi } from './client';

// ============================================
// Conformal Prediction
// ============================================

export async function getConformalMethods(): Promise<ConformalMethod[]> {
  return fetchApi('/conformal/methods');
}

export async function getConformalPredictions(request: ConformalRequest): Promise<ConformalResult> {
  return fetchApi('/conformal/predict', {
    method: 'POST',
    body: JSON.stringify(request),
  });
}

export async function compareConformalMethods(
  request: CompareConformalRequest
): Promise<ConformalComparisonResult> {
  return fetchApi('/conformal/compare', {
    method: 'POST',
    body: JSON.stringify(request),
  });
}

// ============================================
// Interval Calibration (R1)
// ============================================

export interface CalibrationRecordDTO {
  model_id: string;
  wflow_id?: string | null;
  alpha: number;
  nominal_coverage: number;
  coverage: number | null;
  interval_width?: number | null;
  winkler_score?: number | null;
  n: number;
}

export interface CalibrationResponse {
  job_id: string;
  /**
   * False when the run never computed prediction intervals (or no truth could
   * be aligned), so the frontend gates the reliability chart on this flag
   * rather than rendering a fabricated curve.
   */
  available: boolean;
  records: CalibrationRecordDTO[];
}

/**
 * Fetch REAL interval-calibration metrics (yardstick coverage / interval_width /
 * winkler per model+alpha) for a completed run. `available` is False when the
 * run produced no prediction intervals.
 */
export async function getIntervalCalibration(
  jobId: string,
  modelId?: string
): Promise<CalibrationResponse> {
  const params = new URLSearchParams();
  if (modelId) params.set('model', modelId);
  const qs = params.toString();
  return fetchApi(`/results/${jobId}/calibration${qs ? `?${qs}` : ''}`);
}

export async function getConformalCoverageDiagnostics(
  workflowId: string,
  options?: {
    model_id?: string;
    group?: string;
  }
): Promise<{
  workflow_id: string;
  model_id?: string;
  diagnostics: Record<string, {
    overall_coverage: number;
    quantile_coverage: Record<string, number>;
    interval_width_stats: {
      min: number;
      max: number;
      mean: number;
      median: number;
      std: number;
    };
    n_predictions: number;
    n_actuals: number;
  }>;
  methods_analyzed: string[];
}> {
  const params = new URLSearchParams();
  if (options?.model_id) params.set('model_id', options.model_id);
  if (options?.group) params.set('group', options.group);

  const queryString = params.toString();
  const endpoint = `/conformal/coverage/${workflowId}${queryString ? `?${queryString}` : ''}`;
  return fetchApi(endpoint);
}
