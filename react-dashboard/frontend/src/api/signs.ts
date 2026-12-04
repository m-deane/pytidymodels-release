/**
 * Expected-sign check. Compares fitted coefficients with the signs declared
 * on the workflow via py_workflows.economic_constraints.check_sign_consistency.
 */

import { fetchApi } from './client';

export interface SignCheckCoefficient {
  variable: string;
  coefficient: number | null;
}

export interface SignCheckRequest {
  expected_signs: Record<string, -1 | 0 | 1>;
  coefficients: SignCheckCoefficient[];
}

export interface SignCheckRow {
  variable: string;
  expected_sign: -1 | 0 | 1;
  estimate: number | null;
  consistent: boolean;
}

export interface SignCheckResponse {
  rows: SignCheckRow[];
  n_violations: number;
}

export async function checkExpectedSigns(request: SignCheckRequest): Promise<SignCheckResponse> {
  return fetchApi('/workflow/sign-check', {
    method: 'POST',
    body: JSON.stringify(request),
  });
}
