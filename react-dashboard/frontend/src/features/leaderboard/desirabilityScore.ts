/**
 * User-defined Derringer-Suich desirability for the leaderboard.
 *
 * The scoring API (`POST /results/{job}/desirability`) accepts `minimize` and
 * `maximize` only. A nominal `target` goal — one peak between the bounds — is
 * the same ramp as `py_recipes.selection.desirability.derringer_desirability`
 * and is scored here, on the test metrics the table already shows. Minimise
 * and maximise edits are still sent to that API (weights included) so the
 * composite stays the one the library computes.
 *
 * The composite is the weighted geometric mean with zero-tolerance: any
 * metric that scores 0 makes the row 0. That matches
 * `WorkflowSetResults.desirability` and the dashboard route.
 */

import type { LeaderboardRow } from './leaderboardTypes';
import { metricTitle } from '../../utils/metricLabels';

export type DesirabilityGoal = 'minimize' | 'maximize' | 'target';

/** One metric as the editor holds it, before the numbers are checked. */
export interface DesirabilityDraftMetric {
  metric: string;
  included: boolean;
  goal: DesirabilityGoal;
  low: string;
  high: string;
  target: string;
  weight: string;
  exponent: string;
}

/** A checked ramp. `target` is set only when `goal` is `target`. */
export interface ParsedDesirabilitySpec {
  metric: string;
  goal: DesirabilityGoal;
  low: number;
  high: number;
  target?: number;
  weight: number;
  exponent: number;
}

export type DesirabilityParseResult =
  | { ok: true; specs: ParsedDesirabilitySpec[] }
  | { ok: false; error: string };

export interface ScorableModel {
  model_id: string;
  wflow_id: string;
  group?: string | null;
  values: Record<string, number | null | undefined>;
}

/** The metric's display name (the shared one in utils/metricLabels). */
export function metricLabel(metric: string): string {
  return metricTitle(metric);
}

export function draftFromTargets(
  targets: Record<string, { goal: 'minimize' | 'maximize'; low: number; high: number }>,
): DesirabilityDraftMetric[] {
  return Object.entries(targets).map(([metric, spec]) => ({
    metric,
    included: true,
    goal: spec.goal,
    low: String(spec.low),
    high: String(spec.high),
    target: String((spec.low + spec.high) / 2),
    weight: '1',
    exponent: '1',
  }));
}

function readNumber(raw: string): number | null {
  if (raw.trim() === '') return null;
  const n = Number(raw);
  return Number.isFinite(n) ? n : null;
}

export function parseDesirabilityDraft(draft: DesirabilityDraftMetric[]): DesirabilityParseResult {
  const included = draft.filter((row) => row.included);
  if (included.length === 0) return { ok: false, error: 'Pick at least one metric.' };

  const specs: ParsedDesirabilitySpec[] = [];
  for (const row of included) {
    const label = metricLabel(row.metric);
    const low = readNumber(row.low);
    const high = readNumber(row.high);
    const weight = readNumber(row.weight);
    const exponent = readNumber(row.exponent);
    if (low === null) return { ok: false, error: `${label} low must be a finite number.` };
    if (high === null) return { ok: false, error: `${label} high must be a finite number.` };
    if (!(low < high)) return { ok: false, error: `${label} needs low < high.` };
    if (weight === null || !(weight > 0)) {
      return { ok: false, error: `${label} weight must be greater than 0.` };
    }
    if (exponent === null || !(exponent > 0)) {
      return { ok: false, error: `${label} exponent must be greater than 0.` };
    }
    if (row.goal !== 'minimize' && row.goal !== 'maximize' && row.goal !== 'target') {
      return { ok: false, error: `${label} goal is not recognised.` };
    }
    let target: number | undefined;
    if (row.goal === 'target') {
      const parsed = readNumber(row.target);
      if (parsed === null || !(low < parsed && parsed < high)) {
        return { ok: false, error: `${label} target must sit strictly between low and high.` };
      }
      target = parsed;
    }
    specs.push({ metric: row.metric, goal: row.goal, low, high, target, weight, exponent });
  }
  return { ok: true, specs };
}

/**
 * Body for `POST /desirability` when every ramp is minimise or maximise.
 * Returns null when a target goal is present: the route rejects that goal.
 */
export function serverDesirabilityBody(specs: ParsedDesirabilitySpec[]): {
  targets: Record<string, { goal: 'minimize' | 'maximize'; low: number; high: number; exponent: number }>;
  weights: Record<string, number>;
} | null {
  if (specs.length === 0 || specs.some((spec) => spec.goal === 'target')) return null;
  const targets: Record<
    string,
    { goal: 'minimize' | 'maximize'; low: number; high: number; exponent: number }
  > = {};
  const weights: Record<string, number> = {};
  for (const spec of specs) {
    if (spec.goal === 'target') return null;
    targets[spec.metric] = {
      goal: spec.goal,
      low: spec.low,
      high: spec.high,
      exponent: spec.exponent,
    };
    weights[spec.metric] = spec.weight;
  }
  return { targets, weights };
}

/** One metric's 0-1 ramp. A missing or non-finite value scores 0. */
export function derringerValue(
  x: number | null | undefined,
  spec: Pick<ParsedDesirabilitySpec, 'goal' | 'low' | 'high' | 'target' | 'exponent'>,
): number {
  if (typeof x !== 'number' || !Number.isFinite(x)) return 0;
  const { goal, low, high, exponent } = spec;
  let d: number;
  if (goal === 'minimize') {
    const span = high - low;
    if (x <= low) d = 1;
    else if (x >= high) d = 0;
    else d = ((high - x) / span) ** exponent;
  } else if (goal === 'target') {
    const target = spec.target;
    if (typeof target !== 'number' || !(low < target && target < high)) return 0;
    if (x <= low || x >= high) d = 0;
    else if (x <= target) d = ((x - low) / (target - low)) ** exponent;
    else d = ((high - x) / (high - target)) ** exponent;
  } else {
    const span = high - low;
    if (x <= low) d = 0;
    else if (x >= high) d = 1;
    else d = ((x - low) / span) ** exponent;
  }
  if (!Number.isFinite(d)) return 0;
  return Math.min(1, Math.max(0, d));
}

/** Weighted geometric mean. Any component at or below 0 zeroes the result. */
export function compositeDesirability(parts: Array<{ d: number; weight: number }>): number {
  if (parts.length === 0) return 0;
  const total = parts.reduce((sum, part) => sum + part.weight, 0);
  if (!(total > 0)) return 0;
  if (parts.some((part) => !(part.d > 0))) return 0;
  let logSum = 0;
  for (const part of parts) logSum += part.weight * Math.log(Math.max(part.d, 1e-12));
  const overall = Math.exp(logSum / total);
  return Number.isFinite(overall) ? overall : 0;
}

export function scoreModels<T extends ScorableModel>(
  models: T[],
  specs: ParsedDesirabilitySpec[],
): Array<T & { desirability: number }> {
  return models.map((model) => {
    const parts = specs.map((spec) => ({
      d: derringerValue(model.values[spec.metric], spec),
      weight: spec.weight,
    }));
    return { ...model, desirability: compositeDesirability(parts) };
  });
}

/**
 * Rank by descending desirability, restarting at 1 inside each group.
 * Rows with no finite score stay unranked at the end of their group.
 * Equal scores keep the order they arrived in.
 */
export function assignDesirabilityRanks(rows: LeaderboardRow[]): LeaderboardRow[] {
  const groupOf = (row: LeaderboardRow) => row.group ?? '';
  const order: string[] = [];
  const seen = new Set<string>();
  for (const row of rows) {
    const group = groupOf(row);
    if (!seen.has(group)) {
      seen.add(group);
      order.push(group);
    }
  }

  const out: LeaderboardRow[] = [];
  for (const group of order) {
    const members = rows.filter((row) => groupOf(row) === group);
    const scored: LeaderboardRow[] = [];
    const unscored: LeaderboardRow[] = [];
    for (const row of members) {
      if (typeof row.desirability === 'number' && Number.isFinite(row.desirability)) scored.push(row);
      else unscored.push(row);
    }
    const sorted = scored
      .map((row, index) => ({ row, index }))
      .sort((a, b) => b.row.desirability! - a.row.desirability! || a.index - b.index)
      .map((entry) => entry.row);
    sorted.forEach((row, index) => out.push({ ...row, rank: index + 1 }));
    for (const row of unscored) out.push({ ...row, rank: null });
  }
  return out;
}
