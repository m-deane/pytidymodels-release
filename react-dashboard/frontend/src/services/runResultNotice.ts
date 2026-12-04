/**
 * Loading a run's stored results, with a failure shown to the user.
 *
 * `loadJobResult` refuses to return a run in part: when some output pages
 * cannot be fetched it throws (`IncompleteOutputsError`). The run is then not
 * in the dashboard, so the user is told which run, why, and given a Retry
 * that loads it again. The notification is the app's own error toast, which
 * stays until it is dismissed.
 */

import { toast } from '../components/ui/toastStore';
import type { WorkflowResult } from '../types/modelResults';
import { logger } from '../utils/logger';
import { loadJobResult, type ResultLabelConfig } from './workflowExecutionService';

export interface RunLoadRequest {
  jobId: string;
  /** Labels the loaded result carries (name, tuning method, metrics). */
  config: ResultLabelConfig;
  /** Title of the failure notification; it names the run. */
  failureTitle: string;
  /** Called with the results once every row is loaded. */
  onLoaded: (result: WorkflowResult) => void;
}

/** The reason shown under the title. */
export function runLoadFailureReason(error: unknown): string {
  return error instanceof Error && error.message
    ? error.message
    : 'The stored results could not be loaded.';
}

/** Show that a run's results were not loaded, with a Retry that loads them again. */
export function notifyRunNotLoaded(request: RunLoadRequest, error: unknown): void {
  logger.warn(`Results of job ${request.jobId} were not loaded:`, error);
  toast.error(request.failureTitle, runLoadFailureReason(error), {
    label: 'Retry',
    onClick: () => {
      void loadRunResultOrNotify(request);
    },
  });
}

/**
 * Load a run's results and hand them to `onLoaded`. On failure nothing is
 * handed over, the failure is shown with a Retry, and null is returned.
 */
export async function loadRunResultOrNotify(request: RunLoadRequest): Promise<WorkflowResult | null> {
  let result: WorkflowResult;
  try {
    result = await loadJobResult(request.jobId, request.config);
  } catch (error) {
    notifyRunNotLoaded(request, error);
    return null;
  }
  request.onLoaded(result);
  return result;
}
