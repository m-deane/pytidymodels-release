/**
 * Polls the server for the progress of the run in flight and puts it in the
 * store, so the running list fills in as methods finish. Polling starts with
 * the run and stops when it ends; one request is in flight at a time. A failed
 * poll (the run is not registered yet, or has just ended) is ignored: the next
 * one, or the run's own response, settles it.
 */

import { useEffect } from 'react';
import { getFeatureSelectionRunStatus } from '../../api/featureSelection';
import { useFeatureSelectionStore } from './featureSelectionStore';

/** Milliseconds between two status requests. */
export const RUN_PROGRESS_POLL_MS = 1500;

export function useRunProgress(pollMs: number = RUN_PROGRESS_POLL_MS): void {
  const running = useFeatureSelectionStore((s) => s.running);
  const runId = useFeatureSelectionStore((s) => s.runId);
  const setRunProgress = useFeatureSelectionStore((s) => s.setRunProgress);

  useEffect(() => {
    if (!running || !runId) return;
    let stopped = false;
    let timer: ReturnType<typeof setTimeout> | undefined;
    const poll = async () => {
      try {
        const status = await getFeatureSelectionRunStatus(runId);
        if (!stopped) setRunProgress(runId, status);
      } catch {
        // Not registered yet or already over; keep what is on screen.
      }
      if (!stopped) timer = setTimeout(poll, pollMs);
    };
    timer = setTimeout(poll, Math.min(pollMs, 500));
    return () => {
      stopped = true;
      if (timer !== undefined) clearTimeout(timer);
    };
  }, [running, runId, pollMs, setRunProgress]);
}
