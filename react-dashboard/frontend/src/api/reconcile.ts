/**
 * Reconciliation API Client
 * Handles hierarchical time series reconciliation for coherent forecasts
 */

import type {
  ReconcileMethodInfo,
  ReconcileRequest,
  ReconcileResult,
  CompareReconcileRequest,
  CompareReconcileResult,
  CoherenceResult,
} from '../types';
import { fetchApi } from './client';

// ============================================
// Reconciliation
// ============================================

export async function getReconcileMethods(): Promise<ReconcileMethodInfo[]> {
  return fetchApi('/reconcile/methods');
}

export async function runReconciliation(request: ReconcileRequest): Promise<ReconcileResult> {
  return fetchApi('/reconcile/reconcile', {
    method: 'POST',
    body: JSON.stringify(request),
  });
}

export async function compareReconciliation(
  request: CompareReconcileRequest
): Promise<CompareReconcileResult> {
  return fetchApi('/reconcile/compare', {
    method: 'POST',
    body: JSON.stringify(request),
  });
}

export async function checkCoherence(
  workflowId: string,
  options?: {
    group_columns?: string;
    total_name?: string;
  }
): Promise<CoherenceResult> {
  const params = new URLSearchParams();
  if (options?.group_columns) params.set('group_columns', options.group_columns);
  if (options?.total_name) params.set('total_name', options.total_name);

  const queryString = params.toString();
  const endpoint = `/reconcile/coherence/${workflowId}${queryString ? `?${queryString}` : ''}`;
  return fetchApi(endpoint);
}
