/**
 * Recipes API Client
 *
 * Surfaces the backend `recommend_recipe_steps` rule engine (ST1 of the
 * recipe-config reimagine) as a typed client method. The backend route
 * (`POST /api/recipes/recommend`) is owned by a separate agent; this module
 * matches its contract exactly and parses the response defensively so a missing
 * tier or field degrades gracefully rather than throwing.
 */

import { fetchApi } from './client';

// ============================================
// Types — match the backend contract exactly
// ============================================

/** A single recommended recipe step from the engine. */
export interface RecipeRecommendation {
  /** The `step_*` type name, e.g. `step_lag`. */
  step: string;
  /** Plain-English justification — shown verbatim (never paraphrased). */
  reason: string;
  /** Suggested params for the step (may be absent / null). */
  params?: Record<string, unknown> | null;
  /** Suggested column selector, e.g. `all_numeric_predictors` (may be absent / null). */
  columns?: string | null;
}

/** Priority-tiered recommendations from the engine. */
export interface RecipeRecommendationsResponse {
  essential: RecipeRecommendation[];
  recommended: RecipeRecommendation[];
  optional: RecipeRecommendation[];
}

export interface RecommendRecipeStepsArgs {
  datasetId: string;
  outcome: string;
  modelType?: string | null;
  intent?: string | null;
  as_of?: {
    vintage_column: string;
    as_of_date: string;
    selection: 'latest' | 'exact';
  };
  date_column?: string;
  group_column?: string;
}

// ============================================
// Defensive parsing
// ============================================

const EMPTY_RESPONSE: RecipeRecommendationsResponse = {
  essential: [],
  recommended: [],
  optional: [],
};

/**
 * Coerce one raw tier entry into a `RecipeRecommendation`, tolerating missing
 * optional fields. Entries without a usable `step` are dropped.
 */
function parseRecommendation(raw: unknown): RecipeRecommendation | null {
  if (!raw || typeof raw !== 'object') return null;
  const rec = raw as Record<string, unknown>;
  const step = typeof rec.step === 'string' ? rec.step : null;
  if (!step) return null;
  return {
    step,
    reason: typeof rec.reason === 'string' ? rec.reason : '',
    params:
      rec.params && typeof rec.params === 'object'
        ? (rec.params as Record<string, unknown>)
        : null,
    columns: typeof rec.columns === 'string' ? rec.columns : null,
  };
}

function parseTier(raw: unknown): RecipeRecommendation[] {
  if (!Array.isArray(raw)) return [];
  return raw
    .map(parseRecommendation)
    .filter((r): r is RecipeRecommendation => r !== null);
}

/**
 * Normalize a raw API response into the tiered shape, defaulting any missing
 * tier to an empty array so consumers can always optional-chain-free index.
 */
export function parseRecommendationsResponse(
  raw: unknown
): RecipeRecommendationsResponse {
  if (!raw || typeof raw !== 'object') return EMPTY_RESPONSE;
  const body = raw as Record<string, unknown>;
  return {
    essential: parseTier(body.essential),
    recommended: parseTier(body.recommended),
    optional: parseTier(body.optional),
  };
}

// ============================================
// API Functions
// ============================================

/**
 * Fetch data-driven recipe-step recommendations for a loaded dataset.
 *
 * Calls `POST /api/recipes/recommend` with the dataset id + outcome (and an
 * optional model type / intent to bias the engine's model-aware branches), and
 * returns the priority-tiered, defensively-parsed step list.
 */
export async function recommendRecipeSteps(
  args: RecommendRecipeStepsArgs
): Promise<RecipeRecommendationsResponse> {
  const body: Record<string, unknown> = {
    dataset_id: args.datasetId,
    outcome: args.outcome,
    model_type: args.modelType ?? null,
    intent: args.intent ?? null,
  };
  if (args.as_of) {
    body.as_of = args.as_of;
    if (args.date_column) body.date_column = args.date_column;
    if (args.group_column) body.group_column = args.group_column;
  }
  const raw = await fetchApi<unknown>('/recipes/recommend', {
    method: 'POST',
    body: JSON.stringify(body),
  });
  return parseRecommendationsResponse(raw);
}
