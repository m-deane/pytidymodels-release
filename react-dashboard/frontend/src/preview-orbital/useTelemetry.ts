/**
 * useTelemetry — REAL app-state telemetry for the end-to-end Orbital variations.
 * Reads the live result + workflow stores (NOT mock data) so the 3D planet and
 * the HUD reflect what the user has actually done: data loaded, runs, models,
 * best metric, execution state. Orchestrator-owned; shared by the HUD + all
 * three variations.
 */
import { useResultsStore } from '../store/resultsStore';
import { useWorkflowStore } from '../store/workflowStore';

export type RunState = 'idle' | 'running' | 'completed' | 'failed' | 'cancelled';

export interface Telemetry {
  hasResults: boolean;
  /** number of completed result sets (runs). */
  runCount: number;
  /** distinct models observed across all results (falls back to runCount). */
  modelCount: number;
  /** best (lowest) test RMSE across all results, or null if none. */
  bestRmse: number | null;
  /** saved workflow-history entries. */
  historyCount: number;
  /** whether the loaded data is grouped/panel. */
  grouped: boolean;
  runState: RunState;
  /** 0..1 overall "activity" for driving scene intensity. */
  activity: number;
}

/** Narrow view of the per-model stats we read (kept loose + defensive). */
interface StatLike {
  model?: string;
  test_rmse?: number;
}

export function useTelemetry(): Telemetry {
  const results = useResultsStore((s) => s.results);
  const history = useWorkflowStore((s) => s.workflowHistory);
  const runState = useWorkflowStore((s) => s.executionStatus.status);
  const groupColumn = useWorkflowStore((s) => s.dataConfig.groupColumn);

  const models = new Set<string>();
  let bestRmse: number | null = null;
  for (const r of results) {
    const stats = (r.modelStats ?? []) as StatLike[];
    for (const s of stats) {
      if (s.model) models.add(s.model);
      if (typeof s.test_rmse === 'number' && s.test_rmse > 0) {
        bestRmse = bestRmse === null ? s.test_rmse : Math.min(bestRmse, s.test_rmse);
      }
    }
  }

  const runCount = results.length;
  const activity = Math.min(1, runCount / 6 + (runState === 'running' ? 0.5 : 0));

  return {
    hasResults: runCount > 0,
    runCount,
    modelCount: models.size || runCount,
    bestRmse,
    historyCount: history.length,
    grouped: Boolean(groupColumn),
    runState,
    activity,
  };
}
