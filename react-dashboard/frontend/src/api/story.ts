/**
 * Story API Client
 * Handles model storytelling and stakeholder explanations
 */

import type {
  StoryCreateRequest,
  CompareStoriesRequest,
  StoryResult,
  StorySummary,
  FeatureImportance,
  FeatureRelationship,
  FeatureStory,
  InteractionEffect,
  ComparisonResult,
  CausalClassification,
} from '../types';
import { fetchApi } from './client';

// ============================================
// Story Creation & Analysis
// ============================================

export interface StoryFromJobRequest {
  job_id: string;
  /** The model the story is about (a story describes one model of the run). */
  model_id?: string;
  /** The selected group of a grouped run. */
  group?: string;
  importance_method?: string;
  top_features?: number;
  generate_narratives?: boolean;
  enhance_llm?: boolean;
  audience?: string;
  name?: string;
  feature_units?: Record<string, string>;
}

export interface LlmStatus {
  available: boolean;
  backend: string | null;
  message: string;
}

export async function createStory(request: StoryCreateRequest): Promise<StoryResult> {
  return fetchApi('/story/create', {
    method: 'POST',
    body: JSON.stringify(request),
  });
}

export async function createStoryFromJob(request: StoryFromJobRequest): Promise<StoryResult> {
  return fetchApi('/story/create-from-job', {
    method: 'POST',
    body: JSON.stringify(request),
  });
}

export async function getLlmStatus(): Promise<LlmStatus> {
  return fetchApi('/story/llm-status');
}

export async function getStorySummary(storyId: string): Promise<StorySummary> {
  return fetchApi(`/story/${storyId}/summary`);
}

export async function getFeatureImportance(
  storyId: string,
  topN?: number
): Promise<FeatureImportance[]> {
  const params = topN ? new URLSearchParams({ top_n: topN.toString() }) : '';
  const endpoint = `/story/${storyId}/features${params ? `?${params}` : ''}`;
  return fetchApi(endpoint);
}

export async function getFeatureRelationships(
  storyId: string,
  features?: string[]
): Promise<FeatureRelationship[]> {
  const params = features
    ? new URLSearchParams(features.map(f => ['features', f]))
    : '';
  const endpoint = `/story/${storyId}/relationships${params ? `?${params}` : ''}`;
  return fetchApi(endpoint);
}

export async function getFeatureStories(storyId: string, maxFeatures: number = 10): Promise<FeatureStory[]> {
  return fetchApi(`/story/${storyId}/feature-stories?max_features=${maxFeatures}`);
}

export async function getInteractionEffects(storyId: string): Promise<InteractionEffect[]> {
  return fetchApi(`/story/${storyId}/interactions`);
}

export interface ModelMechanismResponse {
  story_id: string;
  model_type: string;
  mechanism: string;
}

export async function getModelMechanism(storyId: string): Promise<ModelMechanismResponse> {
  return fetchApi(`/story/${storyId}/mechanism`);
}

export async function compareStories(request: CompareStoriesRequest): Promise<ComparisonResult> {
  return fetchApi('/story/compare', {
    method: 'POST',
    body: JSON.stringify(request),
  });
}

export async function listStories(): Promise<Array<{
  story_id: string;
  name?: string;
  status: string;
  workflow_id: string;
  target: string;
  created_at: string;
}>> {
  return fetchApi('/story/list');
}

export async function deleteStory(storyId: string): Promise<{ status: string; story_id: string }> {
  return fetchApi(`/story/delete/${storyId}`, {
    method: 'DELETE',
  });
}

export async function getCausalClassification(storyId: string): Promise<CausalClassification[]> {
  return fetchApi(`/story/${storyId}/causal-classification`);
}

export async function exportStory(
  storyId: string,
  format: 'html' | 'pdf' | 'pptx' | 'json'
): Promise<{
  story_id: string;
  format: string;
  path: string;
  status: string;
}> {
  return fetchApi(`/story/${storyId}/export/${format}`);
}
