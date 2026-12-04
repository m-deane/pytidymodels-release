/**
 * Formula Generation API Client
 * Handles formula generation, validation, and templates
 */

import type {
  FormulaGenerateRequest,
  FormulaGenerateResult,
  FormulaValidateRequest,
  FormulaValidateResult,
  FormulaTemplate,
} from '../types';
import { fetchApi } from './client';

// ============================================
// Formula Generation
// ============================================

export async function generateFormulas(
  request: FormulaGenerateRequest
): Promise<FormulaGenerateResult> {
  return fetchApi('/formula/generate', {
    method: 'POST',
    body: JSON.stringify(request),
  });
}

export async function validateFormula(
  request: FormulaValidateRequest
): Promise<FormulaValidateResult> {
  return fetchApi('/formula/validate', {
    method: 'POST',
    body: JSON.stringify(request),
  });
}

export async function getFormulaTemplates(): Promise<FormulaTemplate[]> {
  return fetchApi('/formula/templates');
}
