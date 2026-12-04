/**
 * Interpret API Client
 * Handles SHAP analysis and model interpretability
 */

import type {
  ShapRequest,
  ForceRequest,
  DependenceRequest,
  ShapSummary,
  ShapObservations,
  ForcePlotData,
  WaterfallData,
  InteractionData,
  DependencePlotData,
  TemporalShapData,
} from '../types';
import { fetchApi } from './client';

// ============================================
// SHAP Analysis
// ============================================

export async function getShapSummary(request: ShapRequest): Promise<ShapSummary> {
  return fetchApi('/interpret/shap/summary', {
    method: 'POST',
    body: JSON.stringify(request),
  });
}

/** The explained test rows of a model/group, ordered by date. */
export async function getShapObservations(request: ShapRequest): Promise<ShapObservations> {
  return fetchApi('/interpret/shap/observations', {
    method: 'POST',
    body: JSON.stringify(request),
  });
}

export async function getShapForce(request: ForceRequest): Promise<ForcePlotData> {
  return fetchApi('/interpret/shap/force', {
    method: 'POST',
    body: JSON.stringify(request),
  });
}

export async function getShapWaterfall(request: ForceRequest): Promise<WaterfallData> {
  return fetchApi('/interpret/shap/waterfall', {
    method: 'POST',
    body: JSON.stringify(request),
  });
}

export async function getShapInteractions(request: ShapRequest): Promise<InteractionData> {
  return fetchApi('/interpret/shap/interactions', {
    method: 'POST',
    body: JSON.stringify(request),
  });
}

export async function getShapTemporal(request: ShapRequest): Promise<TemporalShapData> {
  return fetchApi('/interpret/shap/temporal', {
    method: 'POST',
    body: JSON.stringify(request),
  });
}

export async function getShapDependence(request: DependenceRequest): Promise<DependencePlotData> {
  return fetchApi('/interpret/shap/dependence', {
    method: 'POST',
    body: JSON.stringify(request),
  });
}

// ============================================
// SHAP on request
// ============================================

/** One model (and group) of a finished run. */
export interface ShapModelRequest {
  workflow_id: string;
  model_id: string;
  group?: string;
}

export interface ShapStatusResponse {
  state: string;
  message: string;
  admin_detail?: string | null;
}

export interface ShapComputeResponse {
  model_id: string;
  group?: string | null;
  n_rows: number;
  n_observations: number;
}

/** Whether a model has SHAP values, can get them now, or why it cannot. */
export async function getShapStatus(request: ShapModelRequest): Promise<ShapStatusResponse> {
  return fetchApi('/interpret/shap/status', {
    method: 'POST',
    body: JSON.stringify(request),
  });
}

/** Compute SHAP values for one model of a finished run and save them with it. */
export async function computeShap(request: ShapModelRequest): Promise<ShapComputeResponse> {
  return fetchApi('/interpret/shap/compute', {
    method: 'POST',
    body: JSON.stringify(request),
  });
}
