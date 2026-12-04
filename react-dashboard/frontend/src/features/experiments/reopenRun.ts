/**
 * Reopen a stored run from the run history.
 *
 * The run's results are loaded by job id through `loadJobResult`, the same
 * call a just-finished run goes through, and added to the results store as
 * the active result. A run the dashboard already holds is only made active.
 */

import type { RunSummary } from '../../api/experiments';
import { loadJobResult, type ResultLabelConfig } from '../../services/workflowExecutionService';
import { useResultsStore } from '../../store/resultsStore';
import { useWorkflowStore, type WorkflowSetConfig } from '../../store/workflowStore';
import type { WorkflowResult } from '../../types/modelResults';
import { useRunIdentityStore } from '../../store/runIdentityStore';
import { runIdentityText } from './runIdentity';

const TUNING_METHODS: ReadonlyArray<WorkflowSetConfig['tuningMethod']> = [
  'grid',
  'random',
  'bayes',
  'race_anova',
  'race_win_loss',
  'sim_anneal',
  'genetic',
  'fit_resamples',
  'none',
];

/**
 * The name a reopened run carries in the dashboard: its own name when it has
 * one, its data file and when it ran ("margins.csv · 15 Nov 2026, 14:43").
 */
export function runLabel(run: Pick<RunSummary, 'ran_at'> & Partial<Pick<RunSummary, 'name' | 'data_file_name'>>): string {
  return runIdentityText({ name: run.name, dataFileName: run.data_file_name, ranAt: run.ran_at });
}

/** Tell the shared run label what the run history knows about a run. */
export function rememberRun(run: RunSummary): void {
  useRunIdentityStore.getState().setIdentity(run.job_id, {
    name: run.name ?? null,
    dataFileId: run.data_file_id,
    dataFileName: run.data_file_name,
  });
}

function labelConfig(run: RunSummary): ResultLabelConfig {
  const tuningMethod = TUNING_METHODS.find((method) => method === run.tuning_method) ?? 'none';
  return {
    recipes: [],
    models: [],
    workflowSetConfig: {
      ...useWorkflowStore.getState().workflowSetConfig,
      name: runLabel(run),
      tuningMethod,
      metrics: [run.primary_metric],
    },
  };
}

export async function reopenRun(run: RunSummary): Promise<WorkflowResult> {
  rememberRun(run);
  const store = useResultsStore.getState();
  const held = store.results.find((r) => r.jobId === run.job_id || r.id === run.job_id);
  if (held) {
    store.setActiveResult(held.id);
    return held;
  }

  const result = await loadJobResult(run.job_id, labelConfig(run));
  const ranAt = new Date(run.ran_at);
  if (!Number.isNaN(ranAt.getTime())) result.timestamp = ranAt;
  // Same rule as a result restored from history: the ranking contract holds
  // only when the stored stats carry server-computed holdout scores.
  if (result.modelStats.some((m) => m.test_rmse_provenance === 'holdout')) {
    result.rankingContract = 'provenance-v1';
  }
  // The run history holds the run's primary metric; Model Comparison ranks on it.
  if (run.primary_metric_source === 'run') result.primaryMetric = run.primary_metric;
  useResultsStore.getState().addResult(result);

  // Keep the run in the workflow history, as a finished run is, so a reload
  // can restore it.
  const workflow = useWorkflowStore.getState();
  if (!workflow.workflowHistory.some((entry) => entry.id === run.job_id)) {
    workflow.addWorkflowHistory({
      id: run.job_id,
      name: result.name,
      timestamp: result.timestamp,
      status: 'completed',
      duration: 0,
      numWorkflows: run.n_models,
      numModels: run.n_models,
      recipes: [],
      models: run.models,
      tuningMethod: run.tuning_method ?? 'none',
      primaryMetric: result.primaryMetric,
    });
  }
  return result;
}
