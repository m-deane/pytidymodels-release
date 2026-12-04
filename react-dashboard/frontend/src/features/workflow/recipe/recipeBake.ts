/**
 * recipeBake — the shared "bake the recipe" fetch path + types (ENH-B12).
 *
 * Split out from RecipePreview.tsx so the component file only exports a
 * component (react-refresh fast-refresh requirement). The classic
 * RecipeManager (UnifiedWorkflowBuilder.tsx) and the new RecipeStudio both call
 * `bakeRecipe()` and render `RecipePreviewModal` from these two sibling modules.
 *
 * `bakeRecipe()` is the single fetch path: it takes the active recipe's formula
 * + enabled steps and the selected file id, POSTs the SAME body the classic
 * builder sent, and maps the backend BakeResponse into the frontend
 * BakePreviewData shape. It returns a tagged result so the caller can surface
 * the right toast (not-deployed / error / ok) — the toast wiring stays at the
 * call site, exactly as the classic builder did it.
 */
import { API_BASE_URL, NETWORK_ERROR_MESSAGE, apiFetch, userFacingMessage } from '../../../api/client';
import type { StepConfig } from '../../../store/workflowStore';
import { serializeStepColumns } from '../../../utils/serializeStepColumns';

export interface BakePreviewData {
  columns: string[];
  rows: Record<string, unknown>[];
  original_columns: string[];
  row_count_before: number;
  row_count_after: number;
  removed_by?: string;
  /** Columns the recipe dropped, attributed to the step that dropped them. */
  dropped_columns?: { name: string; dropped_by: string }[];
  /**
   * Step types the preview could NOT apply and skipped. Load-bearing: the
   * backend dispatches only 45 step types and exactly one selector
   * (`step_vif`), so a recipe built around any other `step_select_*` previews
   * as though nothing was selected. Without this the preview silently
   * misrepresents the recipe.
   */
  unsupported_steps?: string[];
  /** Columns the recipe created (`is_new` on the bake API). */
  new_columns?: string[];
}

/** Shape returned by backend /recipes/bake endpoint */
export interface BakeApiResponse {
  columns?: { name: string; dtype: string; is_new: boolean }[] | null;
  rows?: Record<string, unknown>[] | null;
  row_count_before?: number | null;
  row_count_after?: number | null;
  removed_by?: string | null;
  dropped_columns?: { name: string; dropped_by: string }[] | null;
  unsupported_steps?: string[] | null;
  error?: string | null;
}

/**
 * Tagged result of a bake attempt. `not-deployed` distinguishes a 404 (endpoint
 * not present) from a real error so the caller can show the gentle info toast
 * the classic builder showed; `error` carries a human-readable message.
 */
export type BakeResult =
  | { status: 'ok'; data: BakePreviewData }
  | { status: 'not-deployed' }
  | { status: 'error'; message: string };

/**
 * POST the active recipe's formula + enabled steps to `/recipes/bake` and map
 * the response into BakePreviewData. Mirrors the classic `handlePreviewRecipe`
 * body and mapping verbatim; the caller owns the toast + modal-open side effects.
 */
export async function bakeRecipe(params: {
  fileId: string;
  formula: string;
  steps: StepConfig[];
  maxRows?: number;
}): Promise<BakeResult> {
  const enabledSteps = params.steps
    .filter((s) => s.enabled !== false)
    .map((s) => ({
      type: s.type,
      columns: serializeStepColumns(s.columns),
      params: s.params || {},
    }));

  let resp: Response;
  try {
    resp = await apiFetch(`${API_BASE_URL}/recipes/bake`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        file_id: params.fileId,
        formula: params.formula,
        steps: enabledSteps,
        max_rows: params.maxRows ?? 20,
      }),
    });
  } catch {
    return { status: 'error', message: NETWORK_ERROR_MESSAGE };
  }

  if (resp.status === 404) {
    return { status: 'not-deployed' };
  }

  if (!resp.ok) {
    const err = await resp.json().catch(() => ({ detail: 'Unknown error' }));
    const detail = Array.isArray(err.detail)
      ? err.detail.map((e: { msg?: string }) => e.msg || JSON.stringify(e)).join('; ')
      : err.detail || `Preview failed (${resp.status})`;
    return { status: 'error', message: userFacingMessage(resp.status, err.detail, detail) };
  }

  const rawData: BakeApiResponse = await resp.json();

  if (rawData.error) {
    return { status: 'error', message: rawData.error };
  }

  // Map backend BakeResponse → frontend BakePreviewData
  const bakeColumns = rawData.columns ?? [];
  const allColNames = bakeColumns.map((c) => c.name);
  const originalColNames = bakeColumns.filter((c) => !c.is_new).map((c) => c.name);

  const mapped: BakePreviewData = {
    columns: allColNames,
    rows: rawData.rows ?? [],
    original_columns: originalColNames,
    row_count_before: rawData.row_count_before ?? 0,
    row_count_after: rawData.row_count_after ?? 0,
    removed_by: rawData.removed_by ?? undefined,
    dropped_columns: rawData.dropped_columns ?? undefined,
    unsupported_steps: rawData.unsupported_steps ?? undefined,
    new_columns: bakeColumns.filter((c) => c.is_new).map((c) => c.name),
  };

  return { status: 'ok', data: mapped };
}

/** Recipe-created column names from a bake preview (never the original inputs). */
export function bakeCreatedColumns(data: BakePreviewData): string[] {
  if (data.new_columns && data.new_columns.length > 0) return [...data.new_columns];
  const original = new Set(data.original_columns);
  return data.columns.filter((c) => !original.has(c));
}
