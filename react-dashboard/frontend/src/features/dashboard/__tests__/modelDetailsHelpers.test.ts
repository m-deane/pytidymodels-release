import { describe, it, expect } from 'vitest';
import {
  pickCvFoldRow,
  selectModelCoefficients,
  isFeatureImportanceSet,
  formatPValueCell,
  coefficientReportCells,
  POOLED_COEFFICIENTS_LABEL,
  GLOBAL_FIT_LABEL,
  FIT_KIND_TEXT,
  allGroupsLabel,
  modelFitKinds,
  relationshipScopeNote,
  modelSelectionKey,
  modelSelectionOptions,
  parseModelSelectionKey,
} from '../modelDetailsHelpers';
import type { CoefficientRow, LeaderboardRowDTO } from '../../../types/modelResults';

function lbRow(partial: Partial<LeaderboardRowDTO>): LeaderboardRowDTO {
  return {
    rank: null,
    model_id: 'formula_1_linear_reg',
    model: 'linear_reg',
    wflow_id: 'formula_1_linear_reg',
    group: null,
    primaryValue: null,
    cvTrajectory: null,
    cvTrajectoryMetric: null,
    cvTrajectoryStatus: 'pending',
    ...partial,
  };
}

function coef(partial: Partial<CoefficientRow>): CoefficientRow {
  return {
    variable: 'brent',
    coefficient: 1.5,
    model_id: 'formula_1_linear_reg',
    model: 'linear_reg',
    wflow_id: 'formula_1_linear_reg',
    ...partial,
  } as CoefficientRow;
}

describe('pickCvFoldRow', () => {
  it('prefers the per_fold row over a pending row for the same model', () => {
    const rows = [
      lbRow({ group: 'global', cvTrajectoryStatus: 'pending' }),
      lbRow({
        group: null,
        cvTrajectory: [10.2, 9.8, 11.1, 10.5],
        cvTrajectoryMetric: 'rmse',
        cvTrajectoryStatus: 'per_fold',
      }),
    ];
    const pick = pickCvFoldRow(rows, { modelId: 'formula_1_linear_reg', group: undefined });
    expect(pick.row?.cvTrajectory).toEqual([10.2, 9.8, 11.1, 10.5]);
    expect(pick.groupsWithFolds).toEqual([]);
  });

  it("matches a saved run's 'wf | type' fold row by wflow_id", () => {
    const rows = [
      lbRow({ model_id: 'formula_1_linear_reg', group: 'global' }),
      lbRow({
        model_id: 'formula_1_linear_reg | linear_reg',
        group: null,
        cvTrajectory: [3, 4],
        cvTrajectoryStatus: 'per_fold',
      }),
    ];
    const pick = pickCvFoldRow(rows, {
      modelId: 'formula_1_linear_reg',
      wflowId: 'formula_1_linear_reg',
      group: undefined,
    });
    expect(pick.row?.model_id).toBe('formula_1_linear_reg | linear_reg');
    expect(pick.row?.cvTrajectory).toEqual([3, 4]);
  });

  it("treats 'global', '-' and undefined as one ungrouped key", () => {
    const rows = [
      lbRow({ group: 'global', cvTrajectory: [1, 2, 3], cvTrajectoryStatus: 'per_fold' }),
    ];
    expect(pickCvFoldRow(rows, { modelId: 'formula_1_linear_reg' }).row?.cvTrajectory).toEqual([
      1, 2, 3,
    ]);
    expect(
      pickCvFoldRow(rows, { modelId: 'formula_1_linear_reg', group: '-' }).row?.cvTrajectory,
    ).toEqual([1, 2, 3]);
  });

  it('does not borrow another group series for a real panel group', () => {
    const rows = [
      lbRow({ group: 'Denmark', cvTrajectory: [5, 6], cvTrajectoryStatus: 'per_fold' }),
    ];
    const pick = pickCvFoldRow(rows, { modelId: 'formula_1_linear_reg', group: 'Algeria' });
    expect(pick.row).toBeNull();
    expect(pick.groupsWithFolds).toEqual([]);
  });

  it('lists the groups with folds for a pooled entry of a global fit', () => {
    const rows = [
      lbRow({ group: 'global' }),
      lbRow({ group: 'Denmark', cvTrajectory: [5, 6], cvTrajectoryStatus: 'per_fold' }),
      lbRow({ group: 'Algeria', cvTrajectory: [7, 8], cvTrajectoryStatus: 'per_fold' }),
    ];
    const pick = pickCvFoldRow(rows, { modelId: 'formula_1_linear_reg', group: undefined });
    expect(pick.row).toBeNull();
    expect(pick.groupsWithFolds).toEqual(['Algeria', 'Denmark']);
    const algeria = pickCvFoldRow(rows, { modelId: 'formula_1_linear_reg', group: 'Algeria' });
    expect(algeria.row?.cvTrajectory).toEqual([7, 8]);
    expect(algeria.pooled).toBe(false);
  });

  it("falls back to the pooled series for a group of a standard fit on panel data", () => {
    // Leaderboard of a standard (one model, all countries) fit with
    // walk-forward CV: the fold series is ungrouped, the per-country rows
    // carry no folds of their own.
    const rows = [
      lbRow({
        group: null,
        cvTrajectory: [174.31, 175.22, 183.46, 156.42],
        cvTrajectoryMetric: 'rmse',
        cvTrajectoryStatus: 'per_fold',
      }),
      lbRow({ group: 'global' }),
      lbRow({ group: 'Denmark' }),
      lbRow({ group: 'Algeria' }),
    ];
    const denmark = pickCvFoldRow(rows, { modelId: 'formula_1_linear_reg', group: 'Denmark' });
    expect(denmark.row?.cvTrajectory).toEqual([174.31, 175.22, 183.46, 156.42]);
    expect(denmark.pooled).toBe(true);
    expect(denmark.runHasFolds).toBe(true);
    const pooledEntry = pickCvFoldRow(rows, { modelId: 'formula_1_linear_reg' });
    expect(pooledEntry.pooled).toBe(false);
    expect(pooledEntry.row?.cvTrajectory).toHaveLength(4);
  });

  it('prefers a group series of its own over the pooled series', () => {
    const rows = [
      lbRow({ group: null, cvTrajectory: [1, 2], cvTrajectoryStatus: 'per_fold' }),
      lbRow({ group: 'Denmark', cvTrajectory: [5, 6], cvTrajectoryStatus: 'per_fold' }),
    ];
    const denmark = pickCvFoldRow(rows, { modelId: 'formula_1_linear_reg', group: 'Denmark' });
    expect(denmark.row?.cvTrajectory).toEqual([5, 6]);
    expect(denmark.pooled).toBe(false);
  });

  it('does not borrow another model pooled series and reports whether the run has folds', () => {
    const rows = [
      lbRow({
        model_id: 'formula_1_rand_forest',
        wflow_id: 'formula_1_rand_forest',
        group: null,
        cvTrajectory: [3, 4],
        cvTrajectoryStatus: 'per_fold',
      }),
      lbRow({ group: 'Denmark' }),
    ];
    const pick = pickCvFoldRow(rows, { modelId: 'formula_1_linear_reg', group: 'Denmark' });
    expect(pick.row).toBeNull();
    expect(pick.pooled).toBe(false);
    expect(pick.runHasFolds).toBe(true);
    expect(pickCvFoldRow([lbRow({ group: 'Denmark' })], {
      modelId: 'formula_1_linear_reg',
      group: 'Denmark',
    }).runHasFolds).toBe(false);
  });
});

describe('selectModelCoefficients', () => {
  const pooled = [
    coef({ variable: 'brent', group: 'global' }),
    coef({ variable: 'country[T.Denmark]', group: 'global' }),
  ];

  it('falls back to the pooled rows for a country of a global fit', () => {
    const picked = selectModelCoefficients(pooled, 'formula_1_linear_reg', 'Algeria', true);
    expect(picked.rows.map((r) => r.variable)).toEqual(['brent', 'country[T.Denmark]']);
    expect(picked.groupLabel).toBe(POOLED_COEFFICIENTS_LABEL);
  });

  it("prefers a nested fit's own per-group rows", () => {
    const nested = [
      coef({ variable: 'brent', group: 'Algeria', coefficient: 1 }),
      coef({ variable: 'brent', group: 'Denmark', coefficient: 2 }),
      ...pooled,
    ];
    const picked = selectModelCoefficients(nested, 'formula_1_linear_reg', 'Denmark', true);
    expect(picked.rows).toHaveLength(1);
    expect(picked.rows[0].coefficient).toBe(2);
    expect(picked.groupLabel).toBe('Denmark');
  });

  it('has no badge for a single-series run', () => {
    const picked = selectModelCoefficients(pooled, 'formula_1_linear_reg', undefined, false);
    expect(picked.rows).toHaveLength(2);
    expect(picked.groupLabel).toBeNull();
  });

  it("falls back to the first group's rows when nothing is pooled and no group is selected", () => {
    const nested = [
      coef({ variable: 'brent', group: 'Algeria' }),
      coef({ variable: 'brent', group: 'Denmark' }),
    ];
    const picked = selectModelCoefficients(nested, 'formula_1_linear_reg', undefined, true);
    expect(picked.rows).toHaveLength(1);
    expect(picked.groupLabel).toBe('Algeria');
  });

  it('ignores rows of other models', () => {
    const picked = selectModelCoefficients(
      [coef({ model_id: 'formula_1_rand_forest', group: 'global' })],
      'formula_1_linear_reg',
      'Algeria',
      true,
    );
    expect(picked.rows).toEqual([]);
  });
});

describe('isFeatureImportanceSet', () => {
  it('is true for rand_forest rows without inference', () => {
    const rows = [
      coef({ model: 'rand_forest', std_error: undefined, p_value: null }),
      coef({ model: 'rand_forest', variable: 'wti', p_value: null }),
    ];
    expect(isFeatureImportanceSet(rows, 'rand_forest')).toBe(true);
  });

  it('is false for linear_reg', () => {
    expect(isFeatureImportanceSet([coef({ p_value: 0.04, std_error: 0.2 })], 'linear_reg')).toBe(
      false,
    );
  });

  it('is false for a tree type whose rows carry p-values', () => {
    expect(isFeatureImportanceSet([coef({ p_value: 0.01 })], 'rand_forest')).toBe(false);
  });

  it('keeps a linear model as coefficients even without inference', () => {
    const rows = [coef({ std_error: undefined, p_value: undefined })];
    expect(isFeatureImportanceSet(rows, 'linear_reg')).toBe(false);
  });
});

describe('formatPValueCell', () => {
  it('floors p == 0 and tiny p-values at <0.001', () => {
    expect(formatPValueCell(0)).toBe('<0.001');
    expect(formatPValueCell(4.7895e-5)).toBe('<0.001');
  });

  it('keeps four decimals above the floor', () => {
    expect(formatPValueCell(0.0394)).toBe('0.0394');
  });

  it('prints a dash when missing', () => {
    expect(formatPValueCell(null)).toBe('—');
    expect(formatPValueCell(undefined)).toBe('—');
    expect(formatPValueCell(Number.NaN)).toBe('—');
  });
});

describe('coefficientReportCells', () => {
  it('never prints 0.0000 for a missing std error or p-value', () => {
    const cells = coefficientReportCells(
      coef({ coefficient: 0.31, std_error: undefined, p_value: null, vif: null }),
      false,
    );
    expect(cells.stdError).toBe('—');
    expect(cells.pValue).toBe('—');
    expect(cells.vif).toBe('—');
    expect(cells.value).toBe('0.3100');
  });

  it('blanks inference cells for importances', () => {
    const cells = coefficientReportCells(coef({ coefficient: 0.42, std_error: 0.1, p_value: 0.2 }), true);
    expect(cells.stdError).toBe('—');
    expect(cells.pValue).toBe('—');
    expect(cells.value).toBe('0.4200');
  });

  it('formats real inference values', () => {
    const cells = coefficientReportCells(
      coef({ coefficient: 1.2, std_error: 0.25, p_value: 0, vif: 3.456 }),
      false,
    );
    expect(cells.stdError).toBe('0.2500');
    expect(cells.pValue).toBe('<0.001');
    expect(cells.vif).toBe('3.46');
  });
});

describe('modelFitKinds', () => {
  // Row shapes of the three grouped runs: a global fit stamps fit_mode and
  // labels its train rows per group; a standard fit on panel data has one
  // ungrouped train series; a nested fit has train rows per group.
  const globalRows = [
    { model_id: 'formula_1_linear_reg', group: 'Algeria', split: 'train', fit_mode: 'global' },
    { model_id: 'formula_1_linear_reg', group: 'Denmark', split: 'test', fit_mode: 'global' },
  ];
  const panelRows = [
    { model_id: 'formula_1_linear_reg', group: 'global', split: 'train' },
    { model_id: 'formula_1_linear_reg', group: 'Denmark', split: 'test' },
  ];
  const nestedRows = [
    { model_id: 'formula_1_linear_reg | linear_reg', group: 'Italy', split: 'train' },
    { model_id: 'formula_1_linear_reg | linear_reg', group: 'Italy', split: 'test' },
  ];

  it('tells a global fit from a pooled and a nested one', () => {
    expect(modelFitKinds(globalRows, true).get('formula_1_linear_reg')).toBe('global');
    expect(modelFitKinds(panelRows, true).get('formula_1_linear_reg')).toBe('pooled');
    expect(modelFitKinds(nestedRows, true).get('formula_1_linear_reg | linear_reg')).toBe('nested');
  });

  it('is single for a run without groups and absent for a model without rows', () => {
    const single = modelFitKinds([{ model_id: 'm', group: 'global', split: 'train' }], false);
    expect(single.get('m')).toBe('single');
    expect(modelFitKinds(panelRows, true).get('other_model')).toBeUndefined();
  });

  it('labels the all-groups entry of a global fit apart from a pooled one', () => {
    expect(allGroupsLabel('global')).toBe(GLOBAL_FIT_LABEL);
    expect(GLOBAL_FIT_LABEL).not.toBe(POOLED_COEFFICIENTS_LABEL);
    expect(allGroupsLabel('pooled')).toBe(POOLED_COEFFICIENTS_LABEL);
    expect(allGroupsLabel(undefined)).toBe(POOLED_COEFFICIENTS_LABEL);
    expect(FIT_KIND_TEXT.global).toMatch(/^global/);
    expect(FIT_KIND_TEXT.pooled).toMatch(/^pooled/);
    expect(FIT_KIND_TEXT.single).toBeUndefined();
  });
});

describe('relationshipScopeNote', () => {
  it("names the pooled model and the group's rows", () => {
    expect(
      relationshipScopeNote({ group: 'Denmark', pooled: true, pooled_scope: 'group' }, 'pooled'),
    ).toBe(
      "Denmark has no model of its own: this curve is the pooled model fitted on all groups, evaluated on Denmark's test rows.",
    );
  });

  it('names a global fit as such', () => {
    expect(
      relationshipScopeNote({ group: 'Denmark', pooled: true, pooled_scope: 'group' }, 'global'),
    ).toContain('the global model fitted on all groups');
    expect(relationshipScopeNote({ pooled: true, pooled_scope: 'all_groups' }, 'global')).toBe(
      'This curve is the global model fitted on all groups, evaluated on the test rows of every group.',
    );
  });

  it('does not claim rows for an estimate', () => {
    expect(
      relationshipScopeNote({ group: 'Denmark', pooled: true, pooled_scope: null, approximation: true }, 'pooled'),
    ).toBe('Denmark has no model of its own: this curve is the pooled model fitted on all groups.');
    expect(relationshipScopeNote({ group: 'Italy', approximation: true }, 'nested')).toBeNull();
  });

  it("names a nested group's own model and is silent for a single series", () => {
    expect(relationshipScopeNote({ group: 'Italy', pooled: false }, 'nested')).toBe(
      "Italy's own model, evaluated on Italy's test rows.",
    );
    expect(relationshipScopeNote({ group: null, pooled: false }, 'single')).toBeNull();
  });
});

describe('"Selected Model" picker keys and options (shared by Model Details and Explain)', () => {
  it('keys an entry by model id, or model id and group', () => {
    expect(modelSelectionKey({ model_id: 'lin' })).toBe('lin');
    expect(modelSelectionKey({ model_id: 'lin', group: 'Denmark' })).toBe('lin::Denmark');
    expect(parseModelSelectionKey('lin')).toEqual({ modelId: 'lin', group: undefined });
    expect(parseModelSelectionKey('lin::Denmark')).toEqual({ modelId: 'lin', group: 'Denmark' });
    expect(parseModelSelectionKey('')).toEqual({ modelId: '', group: undefined });
    expect(parseModelSelectionKey(null)).toEqual({ modelId: '', group: undefined });
  });

  it('labels the all-groups entry of a grouped run by how the model was fitted', () => {
    const entries = [
      { model_id: 'lin' },
      { model_id: 'lin', group: 'Denmark' },
      { model_id: 'tree' },
    ];
    expect(modelSelectionOptions(entries, false, new Map())).toEqual([
      { value: 'lin', label: 'lin' },
      { value: 'lin::Denmark', label: 'lin (Denmark)' },
      { value: 'tree', label: 'tree' },
    ]);
    expect(modelSelectionOptions(entries, true, new Map([['lin', 'global'], ['tree', 'pooled']]))).toEqual([
      { value: 'lin', label: 'lin (global · all groups)' },
      { value: 'lin::Denmark', label: 'lin (Denmark)' },
      { value: 'tree', label: 'tree (pooled · all groups)' },
    ]);
  });
});
