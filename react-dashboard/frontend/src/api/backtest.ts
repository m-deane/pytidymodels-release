/**
 * Backtest API Client
 * Handles vintage backtesting and drift analysis
 */

import type {
  VintageCVConfig,
  BacktestRunRequest,
  BacktestResult,
  BacktestMetrics,
  DriftAnalysis,
  BacktestVisualization,
  BacktestListRow,
} from '../types';
import { ApiError, fetchApi } from './client';

// ============================================
// Vintage CV & Backtesting
// ============================================

export async function createVintageCV(
  config: VintageCVConfig,
  dataFileId: string
): Promise<BacktestResult> {
  const params = new URLSearchParams({ data_file_id: dataFileId });
  return fetchApi(`/backtest/vintage-cv?${params.toString()}`, {
    method: 'POST',
    body: JSON.stringify(config),
  });
}

/** Where a backtest stands: `running`, then `completed` or `failed`. */
export async function getBacktestStatus(backtestId: string): Promise<BacktestResult> {
  return fetchApi(`/backtest/status/${encodeURIComponent(backtestId)}`);
}

export interface RunBacktestOptions {
  /** Milliseconds between status polls after a timed-out request. */
  pollIntervalMs?: number;
  /** Replaces the timer between polls (tests). */
  wait?: (ms: number) => Promise<void>;
}

/**
 * Run a backtest and resolve when it has finished.
 *
 * A backtest that outlasts the server's request timeout is answered with a
 * 504 that names the backtest, which carries on in the background. That is
 * not a failure: the status route is polled until the backtest is
 * `completed` or `failed`, and that status is returned.
 */
export async function runBacktest(
  request: BacktestRunRequest,
  options: RunBacktestOptions = {},
): Promise<BacktestResult> {
  const { pollIntervalMs = 3000, wait = (ms) => new Promise<void>((r) => setTimeout(r, ms)) } =
    options;
  try {
    return await fetchApi<BacktestResult>('/backtest/run', {
      method: 'POST',
      body: JSON.stringify(request),
    });
  } catch (error) {
    const backtestId =
      error instanceof ApiError && error.status === 504 ? error.body?.backtest_id : undefined;
    if (typeof backtestId !== 'string' || backtestId.length === 0) throw error;
    for (;;) {
      const status = await getBacktestStatus(backtestId);
      if (status.status !== 'running') return status;
      await wait(pollIntervalMs);
    }
  }
}

export async function getBacktestResults(backtestId: string): Promise<BacktestMetrics> {
  return fetchApi(`/backtest/results/${backtestId}`);
}

export async function getDriftAnalysis(backtestId: string): Promise<DriftAnalysis> {
  return fetchApi(`/backtest/drift-analysis/${backtestId}`);
}

export async function getBacktestVisualization(
  backtestId: string,
  plotType: 'accuracy_over_time' | 'horizon_comparison' | 'vintage_drift' | 'revision_impact'
): Promise<BacktestVisualization> {
  return fetchApi(`/backtest/visualize/${backtestId}/${plotType}`);
}

/**
 * Stored backtests, newest first. With `workflowId`, only the backtests that
 * were run on that workflow run.
 */
export async function listBacktests(workflowId?: string): Promise<BacktestListRow[]> {
  const query = workflowId ? `?${new URLSearchParams({ workflow_id: workflowId }).toString()}` : '';
  return fetchApi(`/backtest/list${query}`);
}

export async function deleteBacktest(backtestId: string): Promise<{ status: string; backtest_id: string }> {
  return fetchApi(`/backtest/delete/${backtestId}`, {
    method: 'DELETE',
  });
}
