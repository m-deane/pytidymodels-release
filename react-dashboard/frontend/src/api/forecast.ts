/**
 * Forecast API Client
 * Handles generating h-step ahead forecasts from fitted workflows
 */

import type {
  ForecastRequest,
  ForecastResult,
  ForecastFrequency,
  ForecastInputs,
  HorizonPreview,
  HorizonPreviewRequest,
} from '../types';
import { fetchApi } from './client';

// ============================================
// Forecast API
// ============================================

export async function generateForecast(request: ForecastRequest): Promise<ForecastResult> {
  return fetchApi('/forecast/generate', {
    method: 'POST',
    body: JSON.stringify(request),
  });
}

export async function getForecastFrequencies(): Promise<ForecastFrequency[]> {
  return fetchApi('/forecast/frequencies');
}

export async function previewHorizon(request: HorizonPreviewRequest): Promise<HorizonPreview> {
  return fetchApi('/forecast/preview', {
    method: 'POST',
    body: JSON.stringify(request),
  });
}

/** The future values one fitted model needs, with the dates to fill. */
export async function getForecastInputs(request: HorizonPreviewRequest): Promise<ForecastInputs> {
  return fetchApi('/forecast/inputs', {
    method: 'POST',
    body: JSON.stringify(request),
  });
}
