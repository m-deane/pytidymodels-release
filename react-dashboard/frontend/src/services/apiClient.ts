/**
 * API Client for py-tidymodels Backend
 * Handles all communication with the FastAPI backend
 */

import { logger } from '../utils/logger';
import { ApiError, apiFetch, errorFromResponse } from '../api/client';
import type { LeaderboardResponse } from '../types/modelResults';

// Types for API requests/responses
export interface WorkflowConfig {
  data_file_id: string;
  /** Display name of the data file, stored with the run. */
  data_file_name?: string;
  column_roles: {
    target: string;
    predictors: string[];
    date?: string;
    group?: string;
    exclude?: string[];
    excluded_groups?: string[];
  };
  split_config: {
    type: string;
    // Proportion mode (single train/test split by fraction). Optional because an
    // explicit-date split sends boundaries instead.
    prop?: number;
    // Explicit-date mode (initial_time_split with exact ISO boundaries). All four
    // are sent together when the user enables explicit dates; the library consumes
    // them as train_start / train_end / test_start / test_end.
    train_start?: string;
    train_end?: string;
    test_start?: string;
    test_end?: string;
  };
  recipes: Array<{
    name: string;
    formula: string;
    steps: Array<{
      type: string;
      columns: Record<string, unknown>;
      params: Record<string, unknown>;
    }>;
  }>;
  models: Array<{
    name: string;
    model_type: string;
    engine: string;
    params: Record<string, unknown>;
  }>;
  workflow_set: {
    mode: string;
    fit_mode: string;
    group_column?: string;
    per_group_prep?: boolean;
    pre_prep_recipes?: boolean;
    // BE9: Nested/grouped fitting options
    min_group_size?: number;
    allow_pooled_fallback?: boolean;
    flatten_folds?: boolean;
  };
  tuning: {
    method: string;
    grid_levels?: number;
    max_iterations?: number;
    race_burn_in?: number;
    race_confidence?: number;
    race_min_margin?: number;
    sim_anneal_restart?: boolean;
    sim_anneal_cooling?: number;
    genetic_population_size?: number;
    genetic_crossover_rate?: number;
    genetic_mutation_rate?: number;
    genetic_elite_count?: number;
    genetic_selection?: string;
    genetic_crossover?: string;
    bayes_n_initial?: number;
    bayes_acquisition?: string;
    bayes_kappa?: number;
    bayes_xi?: number;
    bayes_no_improve?: number;
    sim_anneal_restart_after?: number;
    sim_anneal_initial_temp?: number;
    sim_anneal_cooling_schedule?: string;
    genetic_no_improve?: number;
    genetic_tournament_size?: number;
    genetic_blend_alpha?: number;
    genetic_mutation_scale?: number;
    max_grid_size?: number;
    enforce_max_grid_size?: boolean;
  };
  cv: {
    type: string;
    // Explicit walk-forward-enabled flag. Sent as true when the user turns on
    // time-series CV so the backend validates even without tuning.
    enabled?: boolean;
    initial?: number | string;
    assess?: number | string;
    skip?: number | string;
    slices?: number;
    cumulative?: boolean;
    v?: number;
  };
  metrics: {
    primary: string;
    all: string[];
  };
  execution: {
    n_jobs: number;
    random_seed: number;
    save_intermediate: boolean;
    generate_shap: boolean;
    conformal_intervals: boolean;
    conformal_alpha?: number;
    conformal_method?: string;
    // BE9: Execution options
    verbose?: boolean;
    suppress_warnings?: boolean;
    show_progress?: boolean;
  };
  // R11: variable name → expected sign (-1 decreasing, 0 none, 1 increasing).
  expected_signs?: Record<string, -1 | 0 | 1>;
  // R16: clip, round, threshold, calibration, and equivocal buffer.
  postprocessor?: {
    clip_lower?: number | null;
    clip_upper?: number | null;
    round?: number | null;
    threshold?: number | null;
    positive_class?: string | null;
    negative_class?: string | null;
    calibrate?: string | null;
    calibration_prop?: number | null;
    buffer?: number | null;
  };
  // NaN target handling
  nan_handling?: {
    enabled: boolean;
    strategy: 'none' | 'drop_na' | 'truncate' | 'truncate_and_drop';
    target_column?: string;
    date_column?: string;
  };
  date_window?: {
    date_column?: string;
    group_column?: string;
    start?: string;
    end?: string;
    trim_to_common_start: boolean;
  };
  as_of?: {
    vintage_column: string;
    as_of_date: string;
    selection: 'latest' | 'exact';
    date_column?: string;
    group_column?: string;
  };
  /** The builder's state at submission; stored with the run, never read by the server. */
  builder_state?: Record<string, unknown>;
}

export interface JobStatus {
  job_id: string;
  status: 'pending' | 'running' | 'completed' | 'failed' | 'cancelled';
  progress: number;
  current_workflow?: string;
  current_fold?: number;
  total_folds?: number;
  elapsed_seconds?: number;
  estimated_remaining_seconds?: number;
  error?: string;
}

export interface JobResponse {
  job_id: string;
  status: string;
}

export interface RuntimeEstimate {
  total_workflows: number;
  total_folds: number;
  grid_size: number;
  estimated_minutes: number;
}

export interface ValidationResult {
  valid: boolean;
  errors: string[];
  warnings: string[];
}

export interface OutputRow {
  date: string;
  actuals: number;
  fitted: number;
  forecast: number;
  residuals: number;
  split: string;
  model: string;
  wflow_id: string;
  group?: string;
  model_id: string;
}

export interface CoefficientRow {
  variable: string;
  estimate: number;
  std_error: number;
  p_value: number;
  vif?: number;
  model: string;
  wflow_id: string;
  group?: string;
  model_id: string;
}

export interface StatRow {
  metric: string;
  value: number | string;
  split?: string;
  model: string;
  wflow_id: string;
  group?: string;
  model_id: string;
}

export interface WorkflowResults {
  outputs: OutputRow[];
  coefficients: CoefficientRow[];
  stats: StatRow[];
  cv_results?: Array<Record<string, unknown>>;
  model_stats?: Array<Record<string, unknown>>;
  workflow_errors?: Array<{ wflow_id: string; error: string }>;
  metadata?: {
    n_workflows: number;
    n_models: number;
    n_recipes: number;
    tuning_method: string;
    cv_type: string;
  };
}

// API Configuration
const API_BASE = import.meta.env.VITE_API_URL || '/api';
const DEFAULT_TIMEOUT = 600000; // 10 minute timeout for API calls (workflow execution can take 10+ minutes for large workflowsets)

class APIClient {
  private baseUrl: string;
  private timeout: number;
  private _isAvailable: boolean | null = null;

  constructor(baseUrl: string = API_BASE, timeout: number = DEFAULT_TIMEOUT) {
    this.baseUrl = baseUrl;
    this.timeout = timeout;
  }

  /**
   * Check if the backend API is available
   */
  async isBackendAvailable(): Promise<boolean> {
    if (this._isAvailable !== null) {
      return this._isAvailable;
    }

    try {
      const controller = new AbortController();
      const timeoutId = setTimeout(() => controller.abort(), 2000); // Quick 2s check

      // Health endpoint is at root level, not under /api.
      // L-D2: Use new URL() for robust path resolution — handles both
      // relative ('/api') and absolute ('https://api.example.com/api')
      // baseUrl values without greedily replacing intermediate '/api'
      // segments (e.g. in 'https://api.example.com/api').
      const origin = typeof window !== 'undefined' ? window.location.origin : 'http://localhost';
      const base = this.baseUrl.startsWith('http')
        ? this.baseUrl
        : origin.replace(/\/$/, '') + this.baseUrl;
      const healthUrl = new URL('/health', base).toString();
      const response = await apiFetch(healthUrl, {
        method: 'GET',
        signal: controller.signal,
      });

      clearTimeout(timeoutId);
      if (response.ok) {
        this._isAvailable = true;
      }
      return response.ok;
    } catch {
      // Don't cache failures — let the next execute attempt retry the check
      return false;
    }
  }

  /**
   * Reset the availability cache (useful for retrying)
   */
  resetAvailabilityCache(): void {
    this._isAvailable = null;
  }

  private async fetch<T>(endpoint: string, options?: RequestInit): Promise<T> {
    const url = `${this.baseUrl}${endpoint}`;

    // Create abort controller for timeout
    const controller = new AbortController();
    const timeoutId = setTimeout(() => controller.abort(), this.timeout);

    try {
      const response = await apiFetch(url, {
        ...options,
        signal: controller.signal,
        headers: {
          'Content-Type': 'application/json',
          ...options?.headers,
        },
      });

      clearTimeout(timeoutId);

      if (!response.ok) {
        throw await errorFromResponse(response, {
          fallback: `API error: ${response.status}`,
          statusTextAsDetail: false,
          format: (detail, fallback) => {
            if (typeof detail === 'string') return detail;
            if (Array.isArray(detail)) {
              // FastAPI Pydantic validation errors: [{loc, msg, type}, ...]
              return detail
                .map((e: { msg?: string; loc?: string[] }) =>
                  e.msg ? `${(e.loc || []).slice(-1).join('.')}: ${e.msg}` : JSON.stringify(e)
                )
                .join('; ');
            }
            return fallback;
          },
        });
      }

      return response.json();
    } catch (error) {
      clearTimeout(timeoutId);

      // Mark backend as unavailable on connection errors
      if (error instanceof Error) {
        if (error.name === 'AbortError') {
          this._isAvailable = false;
          throw new Error(`Backend request timed out after ${Math.round(this.timeout / 1000)}s. For large workflowsets, execution is tracked via polling and should continue on the server.`);
        }
        if (error instanceof ApiError && error.status === 0) {
          this._isAvailable = false;
        }
      }

      throw error;
    }
  }

  // ============================================
  // Workflow Endpoints
  // ============================================

  async validateWorkflow(config: WorkflowConfig): Promise<ValidationResult> {
    return this.fetch<ValidationResult>('/workflow/validate', {
      method: 'POST',
      body: JSON.stringify(config),
    });
  }

  async estimateRuntime(config: WorkflowConfig): Promise<RuntimeEstimate> {
    return this.fetch<RuntimeEstimate>('/workflow/estimate', {
      method: 'POST',
      body: JSON.stringify(config),
    });
  }

  async runWorkflow(config: WorkflowConfig): Promise<JobResponse> {
    return this.fetch<JobResponse>('/workflow/run', {
      method: 'POST',
      body: JSON.stringify(config),
    });
  }

  async getJobStatus(jobId: string): Promise<JobStatus> {
    return this.fetch<JobStatus>(`/workflow/status/${jobId}`);
  }

  async cancelJob(jobId: string): Promise<{ status: string; job_id: string }> {
    return this.fetch(`/workflow/cancel/${jobId}`, {
      method: 'DELETE',
    });
  }

  // ============================================
  // Results Endpoints
  // ============================================

  async getOutputs(
    jobId: string,
    options?: {
      model?: string;
      group?: string;
      split?: string;
      limit?: number;
      /** Rows to skip; with `limit` it pages through the run's `total` rows. */
      offset?: number;
    }
  ): Promise<{ file_id: string; rows: number; data: OutputRow[]; columns: string[]; total?: number }> {
    const params = new URLSearchParams();
    if (options?.model) params.set('model', options.model);
    if (options?.group) params.set('group', options.group);
    if (options?.split) params.set('split', options.split);
    if (options?.limit) params.set('limit', options.limit.toString());
    if (options?.offset) params.set('offset', options.offset.toString());

    const queryString = params.toString();
    const endpoint = `/results/${jobId}/outputs${queryString ? `?${queryString}` : ''}`;
    return this.fetch(endpoint);
  }

  async getCoefficients(
    jobId: string,
    options?: { model?: string; group?: string }
  ): Promise<CoefficientRow[]> {
    const params = new URLSearchParams();
    if (options?.model) params.set('model', options.model);
    if (options?.group) params.set('group', options.group);

    const queryString = params.toString();
    const endpoint = `/results/${jobId}/coefficients${queryString ? `?${queryString}` : ''}`;
    return this.fetch(endpoint);
  }

  async getStats(
    jobId: string,
    options?: { model?: string; group?: string }
  ): Promise<StatRow[]> {
    const params = new URLSearchParams();
    if (options?.model) params.set('model', options.model);
    if (options?.group) params.set('group', options.group);

    const queryString = params.toString();
    const endpoint = `/results/${jobId}/stats${queryString ? `?${queryString}` : ''}`;
    return this.fetch(endpoint);
  }

  async listModels(jobId: string): Promise<Array<{
    model_id: string;
    model_type: string;
    workflow: string;
    group?: string;
    formula?: string;
  }>> {
    return this.fetch(`/results/${jobId}/models`);
  }

  async listGroups(jobId: string): Promise<string[]> {
    return this.fetch(`/results/${jobId}/groups`);
  }

  async listWorkflows(jobId: string): Promise<string[]> {
    return this.fetch(`/results/${jobId}/workflows`);
  }

  async getSummaryStats(
    jobId: string,
    models?: string[]
  ): Promise<Array<Record<string, unknown>>> {
    const params = new URLSearchParams();
    if (models) {
      models.forEach((m) => params.append('models', m));
    }

    const queryString = params.toString();
    const endpoint = `/results/${jobId}/summary${queryString ? `?${queryString}` : ''}`;
    return this.fetch(endpoint);
  }

  async getCVResults(jobId: string): Promise<Array<Record<string, unknown>>> {
    return this.fetch(`/results/${jobId}/cv`);
  }

  /**
   * Fetch the server-ranked leaderboard with GENUINE per-fold CV sparkline
   * trajectories (I9). Rows lacking real fold-level data carry
   * `cvTrajectory: null` + `cvTrajectoryStatus: 'pending'` — never fabricated.
   */
  async getLeaderboard(
    jobId: string,
    primaryMetric?: string
  ): Promise<LeaderboardResponse> {
    const params = new URLSearchParams();
    if (primaryMetric) params.set('primary_metric', primaryMetric);
    const queryString = params.toString();
    const endpoint = `/results/${jobId}/leaderboard${queryString ? `?${queryString}` : ''}`;
    return this.fetch(endpoint);
  }

  async getWorkflowErrors(jobId: string): Promise<Array<{ wflow_id: string; error: string; kind?: string }>> {
    return this.fetch(`/results/${jobId}/errors`);
  }

  async getSelectedFeatures(
    jobId: string
  ): Promise<{ job_id: string; selected_features: Record<string, unknown> }> {
    return this.fetch(`/results/${jobId}/selected-features`);
  }

  async importResultBundle(payload: {
    job_id: string;
    bundle_path?: string;
    outputs?: Array<Record<string, unknown>>;
    coefficients?: Array<Record<string, unknown>>;
    stats?: Array<Record<string, unknown>>;
  }): Promise<{ job_id: string; status: string; message: string }> {
    return this.fetch('/results/import-bundle', {
      method: 'POST',
      body: JSON.stringify(payload),
    });
  }

  async getSHAPValues(
    jobId: string,
    modelId: string,
    group?: string
  ): Promise<{
    model: string;
    features: string[];
    values: number[][];
    base_value: number;
  }> {
    const params = new URLSearchParams();
    if (group) params.set('group', group);

    const queryString = params.toString();
    const endpoint = `/results/${jobId}/shap/${encodeURIComponent(modelId)}${queryString ? `?${queryString}` : ''}`;
    return this.fetch(endpoint);
  }

  async getPDPData(
    jobId: string,
    modelId: string,
    variable: string,
    includeICE?: boolean,
    plotType?: string,
    group?: string,
  ): Promise<{
    model: string;
    variable: string;
    x_values: number[];
    y_values: number[];
    ice_lines?: number[][];
    // Honesty flags (backend results.py PDPResponse): when the curve is a
    // linear-from-coefficients approximation rather than a real partial-dependence
    // line, the frontend must label it.
    approximation?: boolean;
    method?: string;
    // Which rows the curve is computed on: the requested group, and whether
    // the model is one fitted on every group (`pooled`) evaluated on that
    // group's rows ('group') or on every group's rows ('all_groups').
    group?: string | null;
    pooled?: boolean;
    pooled_scope?: 'group' | 'all_groups' | null;
    // For a curve computed from the fitted model: the outcome column, the
    // observed feature values behind the curve and its suitability caveats.
    outcome?: string | null;
    observed_values?: number[] | null;
    caveats?: Array<{ code: string; message: string }>;
  }> {
    const params = new URLSearchParams();
    params.set('variable', variable);
    if (includeICE) params.set('include_ice', 'true');
    if (plotType) params.set('plot_type', plotType);
    if (group) params.set('group', group);

    const endpoint = `/results/${jobId}/pdp/${encodeURIComponent(modelId)}?${params.toString()}`;
    return this.fetch(endpoint);
  }

  // ============================================
  // Data Endpoints
  // ============================================

  async uploadFile(file: File): Promise<{ file_id: string; filename: string; rows: number; columns: string[] }> {
    const formData = new FormData();
    formData.append('file', file);

    const response = await apiFetch(`${this.baseUrl}/data/upload`, {
      method: 'POST',
      body: formData,
    });

    if (!response.ok) {
      throw await errorFromResponse(response, {
        fallback: `Upload failed: ${response.status}`,
        statusTextAsDetail: false,
      });
    }

    return response.json();
  }

  async getDataPreview(fileId: string, limit?: number): Promise<{
    file_id: string;
    rows: number;
    columns: string[];
    data: Array<Record<string, unknown>>;
  }> {
    const params = limit ? `?limit=${limit}` : '';
    return this.fetch(`/data/preview/${fileId}${params}`);
  }

  async getColumnInfo(fileId: string): Promise<{
    file_id: string;
    columns: Array<{
      name: string;
      dtype: string;
      nullable: boolean;
      sample_values: unknown[];
    }>;
  }> {
    // L1: the backend route is GET /data/{file_id}/columns (data.py), NOT
    // /data/columns/{file_id}. The old path 404'd; it had zero callers so the
    // break was latent, but the URL is fixed here so any future caller works.
    return this.fetch(`/data/${fileId}/columns`);
  }

  // ============================================
  // WebSocket Progress Monitoring
  // ============================================

  monitorWorkflowProgress(
    jobId: string,
    callbacks: {
      onProgress?: (progress: number, message: string) => void;
      onWorkflowStart?: (workflow: string, index: number, total: number) => void;
      // C9(c): the backend now emits workflow_complete with the SAME shape as
      // workflow_start ({type,workflow,index,total}); it never carried a
      // `metric` field. Mirror that shape so the case is genuinely live.
      onWorkflowComplete?: (workflow: string, index: number, total: number) => void;
      onComplete?: (summary: Record<string, unknown>) => void;
      onError?: (error: string) => void;
      // C9(b): the backend emits {type:'cancelled'} on DELETE /cancel (and a
      // reconnect `status` snapshot may report status:'cancelled'). Surfaced as
      // a distinct callback so callers can render a neutral cancelled state
      // rather than an error, and stop the poll fallback.
      onCancelled?: () => void;
      onHeartbeat?: () => void;
      /**
       * Fired whenever the underlying socket transitions open/closed.
       * `true` on `ws.onopen`, `false` on `ws.onclose` / `ws.onerror`.
       * Callers use this to gate the status-poll fallback so polling only
       * runs while the WebSocket is disconnected (QW-11).
       */
      onConnectionChange?: (connected: boolean) => void;
    }
  ): () => void {
    const wsUrl = this.baseUrl.replace(/^http/, 'ws') + `/workflow/progress/${jobId}`;
    let ws: WebSocket;
    let stopped = false;
    let completed = false;
    let reconnectTimer: ReturnType<typeof setTimeout> | null = null;

    const connect = () => {
      ws = new WebSocket(wsUrl);

      ws.onopen = () => {
        callbacks.onConnectionChange?.(true);
      };

      ws.onmessage = (event) => {
        try {
          const data = JSON.parse(event.data);

          switch (data.type) {
            case 'progress':
              callbacks.onProgress?.(data.progress, data.message || '');
              break;
            case 'workflow_start':
              callbacks.onWorkflowStart?.(data.workflow, data.index, data.total);
              break;
            case 'workflow_complete':
              callbacks.onWorkflowComplete?.(data.workflow, data.index, data.total);
              break;
            case 'completed':
              completed = true;
              callbacks.onComplete?.(data.summary || {});
              break;
            case 'cancelled':
              // C9(b): user-initiated cancellation. Mark completed so the
              // onclose reconnect does not fire, and surface it as a cancel
              // (not an error) so the poll fallback stops and the UI shows a
              // neutral cancelled state.
              completed = true;
              callbacks.onCancelled?.();
              break;
            case 'error':
              completed = true;
              callbacks.onError?.(data.error);
              break;
            case 'heartbeat':
              callbacks.onHeartbeat?.();
              break;
            case 'status':
              callbacks.onProgress?.(data.progress || 0, '');
              // Handle reconnect-after-completion: backend re-sends current status
              // when a new WS connection is accepted. Check the status field so we
              // don't miss the 'completed' or 'failed' outcome in this case.
              if (data.status === 'completed') {
                completed = true;
                callbacks.onComplete?.(data.summary || {});
              } else if (data.status === 'cancelled') {
                // C9(b): a reconnect after cancellation re-sends the snapshot;
                // surface it so a WS that reconnects post-cancel still stops.
                completed = true;
                callbacks.onCancelled?.();
              } else if (data.status === 'failed' || data.status === 'error') {
                completed = true;
                // If the WebSocket message carries no error detail, fetch the full
                // job status via HTTP so the user sees the actual error message
                // (e.g. "Date column 'Date' is not sorted in ascending order")
                // rather than a generic "Workflow failed" fallback.
                if (data.error) {
                  callbacks.onError?.(data.error);
                } else {
                  // Fire-and-forget: resolve the real error then report it.
                  // The HTTP fetch is non-blocking — if it fails we still fall back.
                  this.getJobStatus(jobId)
                    .then((jobStatus) => {
                      callbacks.onError?.(jobStatus.error || 'Workflow failed');
                    })
                    .catch(() => {
                      callbacks.onError?.('Workflow failed');
                    });
                }
              }
              break;
          }
        } catch (e) {
          logger.error('Failed to parse WebSocket message:', e);
        }
      };

      ws.onerror = () => {
        // Don't reject — polling handles recovery; just let onclose reconnect
        logger.warn('WebSocket error for job', jobId);
        callbacks.onConnectionChange?.(false);
      };

      ws.onclose = () => {
        callbacks.onConnectionChange?.(false);
        if (stopped || completed) return;
        // Reconnect after a short delay so we don't miss the 'completed' message
        logger.debug('WebSocket closed unexpectedly, reconnecting in 2s...');
        reconnectTimer = setTimeout(connect, 2000);
      };
    };

    connect();

    // Return cleanup function
    return () => {
      stopped = true;
      if (reconnectTimer) clearTimeout(reconnectTimer);
      if (ws.readyState === WebSocket.OPEN || ws.readyState === WebSocket.CONNECTING) {
        ws.close();
      }
    };
  }
}

// Export singleton instance
export const apiClient = new APIClient();

// Export class for testing/custom instances
export { APIClient };
