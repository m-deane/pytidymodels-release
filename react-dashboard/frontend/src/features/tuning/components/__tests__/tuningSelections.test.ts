/**
 * Tuning tab helpers: the filter chips' on/off state and the configuration
 * each tuned workflow selected.
 */
import { describe, it, expect } from 'vitest';
import {
  chipIsOn,
  chipsOnCount,
  passesChipFilter,
  shownWorkflows,
  toggleChip,
  workflowSelections,
} from '../tuningSelections';

const ALL = ['boost_tree', 'linear_reg', 'rand_forest'];

describe('filter chips', () => {
  it('has every chip on when no filter has been set', () => {
    expect(ALL.map((id) => chipIsOn(null, id))).toEqual([true, true, true]);
    expect(chipsOnCount(null, ALL)).toBe(3);
    expect(passesChipFilter(null, 'linear_reg')).toBe(true);
  });

  it('turns one chip off from the unfiltered state and keeps the others on', () => {
    const next = toggleChip(null, 'linear_reg', ALL);
    expect(next).not.toBeNull();
    expect(ALL.map((id) => chipIsOn(next, id))).toEqual([true, false, true]);
    expect(passesChipFilter(next, 'linear_reg')).toBe(false);
    expect(passesChipFilter(next, 'boost_tree')).toBe(true);
    expect(chipsOnCount(next, ALL)).toBe(2);
  });

  it('returns to no filter when the last missing chip is turned back on', () => {
    const off = toggleChip(null, 'linear_reg', ALL);
    expect(toggleChip(off, 'linear_reg', ALL)).toBeNull();
  });

  it('shows nothing of a kind when every chip is off, and builds up from there', () => {
    const none = new Set<string>();
    expect(ALL.map((id) => chipIsOn(none, id))).toEqual([false, false, false]);
    expect(passesChipFilter(none, 'linear_reg')).toBe(false);
    const one = toggleChip(none, 'rand_forest', ALL);
    expect(ALL.map((id) => chipIsOn(one, id))).toEqual([false, false, true]);
  });

  it('never filters out a row that carries no value for the chip', () => {
    expect(passesChipFilter(new Set<string>(), undefined)).toBe(true);
    expect(passesChipFilter(new Set(['a']), null)).toBe(true);
  });
});

const row = (wflow: string, model: string, params: Record<string, unknown>, mean: number, extra = {}) => ({
  params,
  metric: 'rmse',
  mean,
  std: 1.5,
  n: 3,
  wflow_id: wflow,
  model,
  source: 'tuning',
  ...extra,
});

const LR = 'formula_1_linear_reg';
const BT = 'formula_1_boost_tree';
const RF = 'formula_1_rand_forest';

const COMBOS = [
  row(LR, 'linear_reg', { penalty: 1, mixture: 1 }, 41.67),
  row(LR, 'linear_reg', { penalty: 0.001, mixture: 0 }, 41.69),
  row(BT, 'boost_tree', { trees: 50, tree_depth: 3 }, 48.31),
  row(BT, 'boost_tree', { trees: 200, tree_depth: 6 }, 50.2),
  row(RF, 'rand_forest', { trees: 50 }, 45.0),
  row(RF, 'rand_forest', { trees: 200 }, 44.1),
  // A final-fit score with the selected values: never a tuning candidate.
  row(RF, 'rand_forest', { trees: 200 }, 12.3, { source: 'final_fit' }),
];

describe('workflowSelections', () => {
  const landscape = {
    combinations: COMBOS,
    best_params: { penalty: 1, mixture: 1 },
    one_se_params: null,
    best_wflow_id: LR,
    selections: [
      { wflow_id: LR, best_params: { penalty: 1, mixture: 1 }, one_se_params: { penalty: 1, mixture: 1 } },
      { wflow_id: BT, best_params: { trees: 50, tree_depth: 3 }, one_se_params: null },
      { wflow_id: RF, best_params: { trees: 200 }, one_se_params: { trees: 50 } },
    ],
  };

  it('gives one entry per tuned workflow with that workflow\'s own parameters and score', () => {
    const rows = workflowSelections(landscape, 'rmse');
    expect(rows.map((r) => r.wflowId)).toEqual([LR, BT, RF]);
    expect(rows.map((r) => r.model)).toEqual(['linear_reg', 'boost_tree', 'rand_forest']);
    expect(rows[1].bestParams).toEqual({ trees: 50, tree_depth: 3 });
    expect(rows[1].best?.mean).toBe(48.31);
    // The tuning row, not the final-fit score that shares the values.
    expect(rows[2].best?.mean).toBe(44.1);
  });

  it('reports a 1-SE alternative only where it differs from the selected parameters', () => {
    const rows = workflowSelections(landscape, 'rmse');
    expect(rows[0].oneSeParams).toBeNull();
    expect(rows[1].oneSeParams).toBeNull();
    expect(rows[2].oneSeParams).toEqual({ trees: 50 });
    expect(rows[2].oneSe?.mean).toBe(45.0);
  });

  it('never borrows another workflow\'s score for equal parameter values', () => {
    const shared = {
      ...landscape,
      combinations: [...COMBOS, row(BT, 'boost_tree', { trees: 200 }, 99)],
    };
    expect(workflowSelections(shared, 'rmse')[2].best?.wflow_id).toBe(RF);
  });

  it('keeps to the shown metric and leaves the score empty when no row matches', () => {
    const rows = workflowSelections(landscape, 'mae');
    expect(rows).toHaveLength(3);
    expect(rows.every((r) => r.best === null)).toBe(true);
  });

  it('falls back to the single top-level selection on results that record no list', () => {
    const legacy = {
      combinations: COMBOS,
      best_params: { penalty: 1, mixture: 1 },
      one_se_params: { penalty: 0.001, mixture: 0 },
      best_wflow_id: LR,
      one_se_wflow_id: LR,
    };
    const rows = workflowSelections(legacy, '');
    expect(rows).toHaveLength(1);
    expect(rows[0].wflowId).toBe(LR);
    expect(rows[0].oneSe?.mean).toBe(41.69);
  });

  it('is empty with no results or no selection', () => {
    expect(workflowSelections(null, 'rmse')).toEqual([]);
    expect(workflowSelections({ combinations: COMBOS, best_params: null, one_se_params: null }, '')).toEqual([]);
  });
});

describe('shownWorkflows', () => {
  it('lists each workflow among the rows once', () => {
    expect(shownWorkflows(COMBOS)).toEqual([BT, LR, RF]);
    expect(shownWorkflows([{ wflow_id: undefined }])).toEqual([]);
  });
});
