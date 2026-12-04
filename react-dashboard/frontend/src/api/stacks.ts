/**
 * Stacks API Client
 * Handles model stacking and ensemble creation
 */

import type {
  StackCreateRequest,
  StackFitRequest,
  StackPredictRequest,
  StackResult,
  StackWeightsResponse,
  StackPredictionsResponse,
} from '../types';
import { fetchApi } from './client';

// ============================================
// Stack Creation & Management
// ============================================

export async function createStack(request: StackCreateRequest): Promise<StackResult> {
  return fetchApi('/stacks/create', {
    method: 'POST',
    body: JSON.stringify(request),
  });
}

export async function fitStack(request: StackFitRequest): Promise<StackResult> {
  return fetchApi('/stacks/fit', {
    method: 'POST',
    body: JSON.stringify(request),
  });
}

export async function predictStack(request: StackPredictRequest): Promise<StackPredictionsResponse> {
  return fetchApi('/stacks/predict', {
    method: 'POST',
    body: JSON.stringify(request),
  });
}

export async function getStackWeights(stackId: string): Promise<StackWeightsResponse> {
  return fetchApi(`/stacks/weights/${stackId}`);
}

export async function listStacks(): Promise<Array<{
  stack_id: string;
  status: string;
  fitted: boolean;
  n_candidates: number;
}>> {
  return fetchApi('/stacks/list');
}

export async function deleteStack(stackId: string): Promise<{ status: string; stack_id: string }> {
  return fetchApi(`/stacks/delete/${stackId}`, {
    method: 'DELETE',
  });
}
