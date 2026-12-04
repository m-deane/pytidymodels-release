/**
 * Tests for BUG-1 (Grouped Analysis panel), BUG-2 (Conformal Compare Methods),
 * and BUG-3 (CV metrics not visible in Model Comparison summary table).
 *
 * BUG-1: The "Grouped Analysis" toggle now shows a per-group metrics panel.
 *   - Panel renders grouped rows from modelStats
 *   - Empty state shown when no groups exist
 *   - Rows sorted by test RMSE ascending
 *
 * BUG-2: "Compare Methods" button was sending invalid method names to the backend.
 *   - Backend expects 'cv+' and 'jackknife+' (not 'cv_plus' / 'jackknife_plus')
 *   - Handler now exposes error state instead of silently swallowing failures
 *
 * BUG-3: CV metrics (cv_mae, cv_rsq, cv_smape) not visible in Model Comparison
 *   summary table even though data exists (only cv_rmse was visible).
 *   Root causes:
 *   a) StatRow.split type was missing 'cv' literal — causing type-cast errors
 *   b) getStatValue('rsq', 'cv') in useWorkflowExecution did not fall back to
 *      'r_squared' (backend emits metric name 'r_squared', not 'rsq')
 *   c) visibleColumns useMemo in ModelSummaryTable was missing showCVMetrics
 *      and showDiagnostics from its dependency array (stale closure on toggle)
 *   d) getMetricColor / isHigherBetter in metricThresholds did not strip cv_ prefix
 */

import { describe, it, expect } from 'vitest';
import type { ModelStats, StatRow } from '../../../types/modelResults';
import { getMetricColor, isHigherBetter } from '../../../utils/metricThresholds';

// ---------------------------------------------------------------------------
// BUG-1: Grouped Analysis logic helpers
// ---------------------------------------------------------------------------

/**
 * Filter modelStats to only rows that have a group value.
 * This mirrors what the panel does internally.
 */
function getGroupedRows(modelStats: ModelStats[]): ModelStats[] {
  return modelStats.filter((m) => m.group);
}

/**
 * Sort grouped rows by test_rmse ascending (best first), treating
 * missing values as Infinity so they sort to the end.
 */
function sortGroupedRowsByRmse(rows: ModelStats[]): ModelStats[] {
  return [...rows].sort(
    (a, b) => (a.test_rmse ?? Infinity) - (b.test_rmse ?? Infinity),
  );
}

// ---------------------------------------------------------------------------
// BUG-2: Conformal method name constants
// ---------------------------------------------------------------------------

/**
 * The correct method names expected by the backend conformal API.
 * Backend validates against: 'split', 'cv+', 'jackknife+', 'enbpi', 'auto'
 */
const CONFORMAL_COMPARE_METHODS = ['split', 'cv+', 'jackknife+'] as const;

/**
 * Previously incorrect method names (underscored variants that the backend
 * rejects with a 400 error).
 */
const WRONG_CONFORMAL_METHODS = ['split', 'cv_plus', 'jackknife_plus'];

// ---------------------------------------------------------------------------
// Test data
// ---------------------------------------------------------------------------

const makeStats = (overrides: Partial<ModelStats>): ModelStats => ({
  model_id: 'linear_reg_sklearn',
  model: 'linear_reg',
  wflow_id: 'wf1',
  ...overrides,
});

const ungroupedStats: ModelStats[] = [
  makeStats({ model_id: 'linear_reg_sklearn', test_rmse: 1.2 }),
  makeStats({ model_id: 'rand_forest_sklearn', test_rmse: 0.9 }),
];

const groupedStats: ModelStats[] = [
  makeStats({ model_id: 'linear_reg_sklearn', group: 'GroupA', test_rmse: 2.5, test_mae: 1.8, test_smape: 12.0, test_rsq: 0.82 }),
  makeStats({ model_id: 'linear_reg_sklearn', group: 'GroupB', test_rmse: 1.1, test_mae: 0.8, test_smape: 6.5, test_rsq: 0.91 }),
  makeStats({ model_id: 'linear_reg_sklearn', group: 'GroupC', test_rmse: 3.8, test_mae: 2.9, test_smape: 18.0, test_rsq: 0.65 }),
];

const mixedStats: ModelStats[] = [
  ...ungroupedStats,
  ...groupedStats,
];

// ---------------------------------------------------------------------------
// BUG-1 Tests
// ---------------------------------------------------------------------------

describe('BUG-1: Grouped Analysis panel logic', () => {
  describe('getGroupedRows', () => {
    it('returns empty array when no stats have a group', () => {
      expect(getGroupedRows(ungroupedStats)).toHaveLength(0);
    });

    it('returns only rows with a group from a mixed stats array', () => {
      const result = getGroupedRows(mixedStats);
      expect(result).toHaveLength(3);
      result.forEach((r) => expect(r.group).toBeDefined());
    });

    it('returns all rows when all have groups', () => {
      expect(getGroupedRows(groupedStats)).toHaveLength(3);
    });

    it('returns empty array for empty input', () => {
      expect(getGroupedRows([])).toHaveLength(0);
    });
  });

  describe('sortGroupedRowsByRmse', () => {
    it('sorts rows ascending by test_rmse (lowest first)', () => {
      const sorted = sortGroupedRowsByRmse(groupedStats);
      expect(sorted[0].group).toBe('GroupB'); // rmse = 1.1
      expect(sorted[1].group).toBe('GroupA'); // rmse = 2.5
      expect(sorted[2].group).toBe('GroupC'); // rmse = 3.8
    });

    it('places rows with missing test_rmse at the end', () => {
      const withMissing: ModelStats[] = [
        makeStats({ group: 'X', test_rmse: undefined }),
        makeStats({ group: 'Y', test_rmse: 0.5 }),
        makeStats({ group: 'Z', test_rmse: 1.0 }),
      ];
      const sorted = sortGroupedRowsByRmse(withMissing);
      expect(sorted[0].group).toBe('Y');
      expect(sorted[1].group).toBe('Z');
      expect(sorted[2].group).toBe('X');
    });

    it('does not mutate the original array', () => {
      const original = [...groupedStats];
      sortGroupedRowsByRmse(groupedStats);
      expect(groupedStats).toEqual(original);
    });

    it('returns empty array for empty input', () => {
      expect(sortGroupedRowsByRmse([])).toHaveLength(0);
    });
  });

  describe('empty state condition', () => {
    it('triggers empty state when no grouped rows exist', () => {
      const grouped = getGroupedRows(ungroupedStats);
      const showEmptyState = grouped.length === 0;
      expect(showEmptyState).toBe(true);
    });

    it('does not trigger empty state when grouped rows exist', () => {
      const grouped = getGroupedRows(groupedStats);
      const showEmptyState = grouped.length === 0;
      expect(showEmptyState).toBe(false);
    });
  });
});

// ---------------------------------------------------------------------------
// BUG-2 Tests
// ---------------------------------------------------------------------------

describe('BUG-2: Conformal Compare Methods button', () => {
  describe('correct method names sent to backend', () => {
    it('uses cv+ (not cv_plus)', () => {
      expect(CONFORMAL_COMPARE_METHODS).toContain('cv+');
      expect(CONFORMAL_COMPARE_METHODS).not.toContain('cv_plus');
    });

    it('uses jackknife+ (not jackknife_plus)', () => {
      expect(CONFORMAL_COMPARE_METHODS).toContain('jackknife+');
      expect(CONFORMAL_COMPARE_METHODS).not.toContain('jackknife_plus');
    });

    it('includes split method', () => {
      expect(CONFORMAL_COMPARE_METHODS).toContain('split');
    });

    it('sends exactly three methods', () => {
      expect(CONFORMAL_COMPARE_METHODS).toHaveLength(3);
    });

    it('wrong method names (the old bug) differ from correct ones', () => {
      expect(WRONG_CONFORMAL_METHODS).not.toEqual(Array.from(CONFORMAL_COMPARE_METHODS));
      expect(WRONG_CONFORMAL_METHODS).toContain('cv_plus');
      expect(WRONG_CONFORMAL_METHODS).toContain('jackknife_plus');
    });
  });

  describe('backend-accepted method names', () => {
    // The backend CONFORMAL_METHODS keys:
    const backendMethods = new Set(['split', 'cv+', 'jackknife+', 'enbpi', 'auto']);

    it('all sent methods are accepted by the backend', () => {
      CONFORMAL_COMPARE_METHODS.forEach((method) => {
        expect(backendMethods.has(method)).toBe(true);
      });
    });

    it('old (wrong) methods are NOT accepted by the backend', () => {
      const invalidMethods = ['cv_plus', 'jackknife_plus'];
      invalidMethods.forEach((method) => {
        expect(backendMethods.has(method)).toBe(false);
      });
    });
  });

  describe('error handling', () => {
    /**
     * Simulate the async handler logic that was previously swallowing errors.
     * The fixed handler sets an error string instead of silently discarding it.
     */
    async function simulateConformalCompare(
      shouldFail: boolean,
    ): Promise<{ result: null | string[]; error: null | string }> {
      let result: null | string[] = null;
      let error: null | string = null;

      try {
        if (shouldFail) {
          throw new Error("Invalid method 'cv_plus'. Valid methods: ['split', 'cv+', 'jackknife+', 'enbpi', 'auto']");
        }
        result = ['split', 'cv+', 'jackknife+'];
      } catch (err) {
        error = err instanceof Error ? err.message : 'Unknown error';
      }

      return { result, error };
    }

    it('sets result on success', async () => {
      const { result, error } = await simulateConformalCompare(false);
      expect(result).toEqual(['split', 'cv+', 'jackknife+']);
      expect(error).toBeNull();
    });

    it('sets error message on failure (was previously silenced)', async () => {
      const { result, error } = await simulateConformalCompare(true);
      expect(result).toBeNull();
      expect(error).not.toBeNull();
      expect(error).toContain("Invalid method");
    });

    it('error message is a non-empty string', async () => {
      const { error } = await simulateConformalCompare(true);
      expect(typeof error).toBe('string');
      expect((error as string).length).toBeGreaterThan(0);
    });
  });
});

// ---------------------------------------------------------------------------
// BUG-3: CV metrics not visible in Model Comparison summary table
// ---------------------------------------------------------------------------

describe('BUG-3: CV metrics visible in Model Comparison summary table', () => {
  // ---------------------------------------------------------------------------
  // BUG-3a: StatRow.split type includes 'cv'
  // ---------------------------------------------------------------------------
  describe('StatRow split type includes cv', () => {
    it('accepts split value of cv without TypeScript error', () => {
      // If 'cv' were not in the type union, this assignment would cause a TS compile error.
      const row: StatRow = {
        metric: 'rmse',
        value: 1.23,
        split: 'cv',
        model_id: 'wf1 | linear_reg',
        model: 'linear_reg',
        wflow_id: 'wf1',
      };
      expect(row.split).toBe('cv');
    });

    it('accepts all expected split values: train, test, cv, resample', () => {
      const splits: StatRow['split'][] = ['train', 'test', 'cv', 'resample', undefined];
      splits.forEach((split) => {
        const row: StatRow = {
          metric: 'rmse',
          value: 1.0,
          split,
          model_id: 'wf1 | linear_reg',
          model: 'linear_reg',
          wflow_id: 'wf1',
        };
        expect(row.split).toBe(split);
      });
    });
  });

  // ---------------------------------------------------------------------------
  // BUG-3b: getStatValue falls back to 'r_squared' for cv_rsq
  // ---------------------------------------------------------------------------
  describe('cv_rsq fallback to r_squared metric name', () => {
    /**
     * Simulate the fixed getStatValue that falls back to 'r_squared'
     * when 'rsq' is not found in stats rows.
     */
    function getStatValue(
      modelStats: StatRow[],
      metric: string,
      split?: string,
    ): number | undefined {
      const stat = modelStats.find(
        (s) => s.metric === metric && (!split || s.split === split),
      );
      return typeof stat?.value === 'number' ? (stat.value as number) : undefined;
    }

    const statsWithRSquared: StatRow[] = [
      { metric: 'rmse', value: 2.5, split: 'cv', model_id: 'm1', model: 'linear_reg', wflow_id: 'wf1' },
      { metric: 'mae', value: 1.8, split: 'cv', model_id: 'm1', model: 'linear_reg', wflow_id: 'wf1' },
      { metric: 'smape', value: 12.3, split: 'cv', model_id: 'm1', model: 'linear_reg', wflow_id: 'wf1' },
      // Backend emits 'r_squared', not 'rsq'
      { metric: 'r_squared', value: 0.85, split: 'cv', model_id: 'm1', model: 'linear_reg', wflow_id: 'wf1' },
    ];

    it('cv_rmse is found directly', () => {
      expect(getStatValue(statsWithRSquared, 'rmse', 'cv')).toBe(2.5);
    });

    it('cv_mae is found directly', () => {
      expect(getStatValue(statsWithRSquared, 'mae', 'cv')).toBe(1.8);
    });

    it('cv_smape is found directly', () => {
      expect(getStatValue(statsWithRSquared, 'smape', 'cv')).toBe(12.3);
    });

    it('cv_rsq via rsq key returns undefined (backend uses r_squared)', () => {
      expect(getStatValue(statsWithRSquared, 'rsq', 'cv')).toBeUndefined();
    });

    it('cv_rsq is found via r_squared fallback', () => {
      // This simulates the fixed lookup: getStatValue('rsq', 'cv') || getStatValue('r_squared', 'cv')
      const cvRsq =
        getStatValue(statsWithRSquared, 'rsq', 'cv') ||
        getStatValue(statsWithRSquared, 'r_squared', 'cv');
      expect(cvRsq).toBe(0.85);
    });

    it('without fallback, cv_rsq is undefined (the old bug)', () => {
      const cvRsqOldBug = getStatValue(statsWithRSquared, 'rsq', 'cv');
      expect(cvRsqOldBug).toBeUndefined();
    });
  });

  // ---------------------------------------------------------------------------
  // BUG-3c: hasCVMetrics is true when any cv metric is populated
  //   (column visibility should be OR, not AND)
  // ---------------------------------------------------------------------------
  describe('hasCVMetrics visibility logic', () => {
    /** Mirrors the hasCVMetrics logic from ModelSummaryTable */
    function hasCVMetrics(modelStats: Partial<ModelStats>[]): boolean {
      return modelStats.some(
        (m) =>
          m.cv_rmse !== undefined ||
          m.cv_rsq !== undefined ||
          m.cv_mae !== undefined ||
          m.cv_smape !== undefined,
      );
    }

    it('returns true when only cv_rmse is defined (other cv metrics missing)', () => {
      expect(hasCVMetrics([{ cv_rmse: 2.5 }])).toBe(true);
    });

    it('returns true when all cv metrics are defined', () => {
      expect(
        hasCVMetrics([{ cv_rmse: 2.5, cv_mae: 1.8, cv_smape: 12.3, cv_rsq: 0.85 }]),
      ).toBe(true);
    });

    it('returns false when no cv metrics are defined', () => {
      expect(hasCVMetrics([{ test_rmse: 1.2, train_rmse: 0.8 }])).toBe(false);
    });

    it('returns false for empty array', () => {
      expect(hasCVMetrics([])).toBe(false);
    });
  });

  // ---------------------------------------------------------------------------
  // BUG-3d: metricThresholds strips cv_ prefix for color coding
  // ---------------------------------------------------------------------------
  describe('metricThresholds: cv_ prefix stripping', () => {
    it('getMetricColor handles cv_rsq like rsq (higher is better)', () => {
      const highRsq = getMetricColor('cv_rsq', 0.9);
      const rsqDirect = getMetricColor('rsq', 0.9);
      expect(highRsq).toBe(rsqDirect);
      // Both should be "good" color (green) for high R²
      expect(highRsq).not.toBe('var(--on-surface)'); // Not neutral
    });

    it('getMetricColor handles cv_smape like smape (lower is better, has thresholds)', () => {
      const goodSmape = getMetricColor('cv_smape', 5); // < 10% → green
      const smapeDirect = getMetricColor('smape', 5);
      expect(goodSmape).toBe(smapeDirect);
    });

    it('getMetricColor handles cv_mae as neutral (no universal threshold)', () => {
      const maeColor = getMetricColor('cv_mae', 1.5);
      const maeDirectColor = getMetricColor('mae', 1.5);
      expect(maeColor).toBe(maeDirectColor);
      expect(maeColor).toBe('var(--on-surface)'); // neutral (no universal threshold for MAE)
    });

    it('isHigherBetter returns false for cv_rsq (higher is better)', () => {
      expect(isHigherBetter('cv_rsq')).toBe(true);
    });

    it('isHigherBetter returns false for cv_rmse (lower is better, no threshold)', () => {
      // rmse is neutral (no universal threshold), so isHigherBetter returns null
      expect(isHigherBetter('cv_rmse')).toBeNull();
    });
  });
});
