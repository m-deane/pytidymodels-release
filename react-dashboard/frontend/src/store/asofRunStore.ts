/**
 * As-of run store.
 *
 * Dashboard tabs unmount when they are left, and an as-of job takes a minute or
 * more, so the job's state lives here instead of in the panel: a running job
 * finishes while another tab is open, and a finished run is still shown on
 * return. In memory only; a page reload starts empty.
 */
import { create } from 'zustand';
import type { AsofResult } from '../api/signals';

export interface AsofRunState {
  /** Id of the finished job the result came from (its charts are fetched by this id). */
  jobId: string | null;
  result: AsofResult | null;
  /** Progress text of the running job; null when no job is running. */
  stage: string | null;
  error: string | null;
}

export const useAsofRunStore = create<AsofRunState>(() => ({
  jobId: null,
  result: null,
  stage: null,
  error: null,
}));
