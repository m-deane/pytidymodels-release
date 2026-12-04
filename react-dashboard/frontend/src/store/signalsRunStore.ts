/**
 * Signals run store.
 *
 * Dashboard tabs unmount when they are left, so the finished three-table run
 * lives here instead of in the tab: its summary, charts and fold-by-fold
 * backtest are still shown on return, and the backtest and "Copy as Python"
 * keep working from the settings the run used. A job still running when the
 * tab is left is cancelled, not kept. In memory only; a page reload starts
 * empty.
 */
import { create } from 'zustand';
import type { SignalsBacktestResult, SignalsDatasetResponse, SignalsRunResult } from '../api/signals';

export type SignalsTableKey = 'fundamentals' | 'forwards' | 'settlements';

/** Settings of the run on screen; the backtest and "Copy as Python" read these, not the live form. */
export interface SignalsRanWith {
  model: string;
  nDates: number;
  /** Explicit dates chosen for the run, or null when the last nDates were used. */
  chosenDates: string[] | null;
  /** The dates the run actually refit at. */
  forecastDates: string[];
  target: string;
  drivers: string[];
  productType: 'outright' | 'spread' | 'margin';
  paths: Record<SignalsTableKey, string>;
}

export interface SignalsRunState {
  /** The registered tables the run used (the backtest runs on the same dataset). */
  dataset: SignalsDatasetResponse | null;
  /** Id of the finished job the result came from (its charts are fetched by this id). */
  jobId: string | null;
  result: SignalsRunResult | null;
  backtest: SignalsBacktestResult | null;
  ranWith: SignalsRanWith | null;
}

export const useSignalsRunStore = create<SignalsRunState>(() => ({
  dataset: null,
  jobId: null,
  result: null,
  backtest: null,
  ranWith: null,
}));
