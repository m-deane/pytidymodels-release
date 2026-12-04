/**
 * Library workflow-set templates (py_workflowsets.templates).
 */

import { fetchApi } from './client';

export interface LibraryTemplate {
  id: string;
  name: string;
  description: string;
}

export interface MaterializeRequest {
  template_id: string;
  formula?: string;
  date_col?: string;
}

export interface MaterializedModel {
  workflow_id: string;
  model_type: string;
  engine: string | null;
}

export interface MaterializeResponse {
  template_id: string;
  description: string;
  models: MaterializedModel[];
  steps: string[];
  skipped: string[];
}

export async function listLibraryTemplates(): Promise<LibraryTemplate[]> {
  return fetchApi('/templates');
}

export async function materializeLibraryTemplate(
  request: MaterializeRequest,
): Promise<MaterializeResponse> {
  return fetchApi('/templates/materialize', {
    method: 'POST',
    body: JSON.stringify(request),
  });
}
