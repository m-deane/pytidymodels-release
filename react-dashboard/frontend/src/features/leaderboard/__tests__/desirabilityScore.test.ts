/**
 * Derringer-Suich ramps for a user-defined desirability, including the
 * nominal target goal the scoring API does not accept.
 */

import { describe, expect, it } from 'vitest';
import { buildLeaderboardRows } from '../leaderboardTypes';
import {
  assignDesirabilityRanks,
  compositeDesirability,
  derringerValue,
  draftFromTargets,
  parseDesirabilityDraft,
  scoreModels,
  serverDesirabilityBody,
} from '../desirabilityScore';
import type { ModelStats } from '../../../types/modelResults';

const ramp = { low: 0, high: 10, exponent: 1 };

describe('derringerValue', () => {
  it('scores a minimise ramp at 1 below low and 0 above high', () => {
    const spec = { ...ramp, goal: 'minimize' as const };
    expect(derringerValue(-1, spec)).toBe(1);
    expect(derringerValue(0, spec)).toBe(1);
    expect(derringerValue(5, spec)).toBe(0.5);
    expect(derringerValue(10, spec)).toBe(0);
    expect(derringerValue(12, spec)).toBe(0);
  });

  it('scores a maximise ramp at 0 below low and 1 above high', () => {
    const spec = { ...ramp, goal: 'maximize' as const };
    expect(derringerValue(0, spec)).toBe(0);
    expect(derringerValue(5, spec)).toBe(0.5);
    expect(derringerValue(10, spec)).toBe(1);
    expect(derringerValue(12, spec)).toBe(1);
  });

  it('raises the minimise ramp to the exponent', () => {
    expect(derringerValue(5, { ...ramp, goal: 'minimize', exponent: 2 })).toBe(0.25);
  });

  it('peaks at the target and falls off on both sides', () => {
    const spec = { ...ramp, goal: 'target' as const, target: 4, exponent: 1 };
    expect(derringerValue(0, spec)).toBe(0);
    expect(derringerValue(2, spec)).toBe(0.5);
    expect(derringerValue(4, spec)).toBe(1);
    expect(derringerValue(7, spec)).toBe(0.5);
    expect(derringerValue(10, spec)).toBe(0);
  });

  it('maps a missing value to 0', () => {
    const spec = { ...ramp, goal: 'minimize' as const };
    expect(derringerValue(undefined, spec)).toBe(0);
    expect(derringerValue(Number.NaN, spec)).toBe(0);
  });
});

describe('compositeDesirability', () => {
  it('is the weighted geometric mean', () => {
    expect(compositeDesirability([{ d: 1, weight: 1 }, { d: 0.25, weight: 1 }])).toBeCloseTo(0.5);
    // 0.25 ** 0.25 === sqrt(0.5)
    expect(
      compositeDesirability([{ d: 1, weight: 3 }, { d: 0.25, weight: 1 }]),
    ).toBeCloseTo(Math.sqrt(0.5));
  });

  it('is 0 when any metric is 0', () => {
    expect(compositeDesirability([{ d: 0, weight: 1 }, { d: 1, weight: 1 }])).toBe(0);
  });
});

describe('parseDesirabilityDraft', () => {
  const base = draftFromTargets({
    rmse: { goal: 'minimize', low: 3, high: 5 },
    r_squared: { goal: 'maximize', low: 0.6, high: 0.85 },
  });

  it('builds a midpoint target from the observed bounds', () => {
    expect(base.find((row) => row.metric === 'rmse')?.target).toBe('4');
  });

  it('refuses a target outside the bounds and a non-positive weight', () => {
    const outside = base.map((row) =>
      row.metric === 'rmse' ? { ...row, goal: 'target' as const, target: '9' } : row,
    );
    const parsed = parseDesirabilityDraft(outside);
    expect(parsed.ok).toBe(false);
    if (!parsed.ok) expect(parsed.error).toMatch(/RMSE target/);

    const heavy = base.map((row) => (row.metric === 'rmse' ? { ...row, weight: '0' } : row));
    const weighted = parseDesirabilityDraft(heavy);
    expect(weighted.ok).toBe(false);
  });

  it('drops an excluded metric and refuses an empty selection', () => {
    const onlyRmse = base.map((row) =>
      row.metric === 'r_squared' ? { ...row, included: false } : row,
    );
    const parsed = parseDesirabilityDraft(onlyRmse);
    expect(parsed.ok).toBe(true);
    if (parsed.ok) expect(parsed.specs.map((spec) => spec.metric)).toEqual(['rmse']);

    const none = base.map((row) => ({ ...row, included: false }));
    expect(parseDesirabilityDraft(none).ok).toBe(false);
  });

  it('sends minimise and maximise to the API and keeps a target goal local', () => {
    const parsed = parseDesirabilityDraft(base);
    expect(parsed.ok).toBe(true);
    if (!parsed.ok) return;
    expect(serverDesirabilityBody(parsed.specs)?.weights).toEqual({ rmse: 1, r_squared: 1 });

    const targeted = parseDesirabilityDraft(
      base.map((row) => (row.metric === 'rmse' ? { ...row, goal: 'target' as const } : row)),
    );
    expect(targeted.ok).toBe(true);
    if (targeted.ok) expect(serverDesirabilityBody(targeted.specs)).toBeNull();
  });
});

describe('scoreModels and ranks', () => {
  it('ranks the model closest to the target first, within each group', () => {
    const specs = parseDesirabilityDraft([
      {
        metric: 'rmse',
        included: true,
        goal: 'target',
        low: '3',
        high: '5',
        target: '4',
        weight: '1',
        exponent: '1',
      },
    ]);
    expect(specs.ok).toBe(true);
    if (!specs.ok) return;
    const scored = scoreModels(
      [
        { model_id: 'A', wflow_id: 'A', group: 'north', values: { rmse: 5 } },
        { model_id: 'C', wflow_id: 'C', group: 'north', values: { rmse: 4 } },
        { model_id: 'B', wflow_id: 'B', group: 'north', values: { rmse: 3 } },
        { model_id: 'A', wflow_id: 'A', group: 'south', values: { rmse: 4 } },
      ],
      specs.specs,
    );
    expect(scored.map((row) => [row.group, row.model_id, row.desirability])).toEqual([
      ['north', 'A', 0],
      ['north', 'C', 1],
      ['north', 'B', 0],
      ['south', 'A', 1],
    ]);

    const stats: ModelStats[] = scored.map((row) => ({
      model_id: row.model_id,
      model: row.model_id,
      wflow_id: row.wflow_id,
      group: row.group ?? undefined,
      test_rmse: row.values.rmse,
      test_rmse_provenance: 'holdout',
    }));
    const built = buildLeaderboardRows(stats, 'test_rmse', { search: '', group: '' }).map((row) => {
      const match = scored.find((item) => item.model_id === row.model_id && item.group === row.group);
      return { ...row, desirability: match?.desirability };
    });
    const ranked = assignDesirabilityRanks(built);
    expect(ranked.map((row) => [row.group, row.model_id, row.rank])).toEqual([
      ['north', 'C', 1],
      ['north', 'B', 2],
      ['north', 'A', 3],
      ['south', 'A', 1],
    ]);
  });
});
