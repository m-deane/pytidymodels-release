/**
 * Exponential polling cadence for long-running workflow status checks
 * (M-P3-5).
 *
 * Phase 3 observed the dashboard hit `/api/workflow/status/<id>` 150+ times
 * during a ~3-minute fit — the fixed 1s cadence hammers the backend. This
 * helper starts at 1s and grows to 5s after 10 polls, capping there.
 */

export interface PollingBackoffConfig {
  /** Initial delay in ms (default 1000). */
  baseDelayMs?: number;
  /** Maximum delay in ms (default 5000). */
  maxDelayMs?: number;
  /** Number of polls before reaching the cap (default 10). */
  rampPolls?: number;
}

/**
 * Return the delay (ms) for the Nth poll (1-indexed). Ramps linearly from
 * baseDelayMs to maxDelayMs over `rampPolls` polls, then stays at maxDelayMs.
 *
 * - poll 1 → baseDelayMs (1000)
 * - poll rampPolls → maxDelayMs (5000)
 * - poll > rampPolls → maxDelayMs
 *
 * Chosen over pure exponential because the range (1s → 5s) is small; linear
 * is easier to reason about and hits the cap after exactly the requested
 * number of polls.
 */
export function pollingDelayMs(pollNumber: number, cfg: PollingBackoffConfig = {}): number {
  const base = cfg.baseDelayMs ?? 1000;
  const max = cfg.maxDelayMs ?? 5000;
  const ramp = Math.max(1, cfg.rampPolls ?? 10);
  if (pollNumber <= 1) return base;
  if (pollNumber >= ramp) return max;
  const fraction = (pollNumber - 1) / (ramp - 1);
  return Math.round(base + (max - base) * fraction);
}
