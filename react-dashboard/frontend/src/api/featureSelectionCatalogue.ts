/**
 * Feature-selection catalogue parsed from the review markdown.
 */

import { fetchApi } from './client';

export interface FeatureSelectionCatalogueRow {
  group: string;
  step: string;
  role: string;
  class_name: string;
  implementation: string;
  needs_outcome: boolean;
  allowlist: boolean;
  test: string;
  studio: string;
  mcp: string;
  textbook: string;
  status: string;
}

export async function getFeatureSelectionCatalogue(): Promise<FeatureSelectionCatalogueRow[]> {
  return fetchApi('/recipes/feature-selection-catalogue');
}
