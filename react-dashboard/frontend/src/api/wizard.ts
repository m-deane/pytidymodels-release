/**
 * Wizard API Client
 * Handles communication with the AI Workflow Setup Wizard backend endpoints.
 */

import { fetchApi } from './client';

// ============================================
// Types
// ============================================

export interface WizardStepConfig {
  type: string;
  columns: string[] | string;
  params: Record<string, unknown>;
}

export interface WizardModelConfig {
  type: string;
  engine: string;
}

export interface WizardWorkflowConfig {
  name: string;
  description: string;
  model: WizardModelConfig;
  recipe_steps: WizardStepConfig[];
  excluded_vars: string[];
}

export interface WizardGenerateRequest {
  description: string;
  target: string;
  columns: string[];
  date_column?: string | null;
  group_column?: string | null;
  max_workflows?: number;
}

export interface WizardGenerateResponse {
  workflows: WizardWorkflowConfig[];
  total: number;
  modeling_goal: string;
}

// ============================================
// API Functions
// ============================================

export async function generateWizardWorkflows(
  request: WizardGenerateRequest
): Promise<WizardGenerateResponse> {
  return fetchApi<WizardGenerateResponse>('/wizard/generate', {
    method: 'POST',
    body: JSON.stringify(request),
  });
}
