/**
 * L3 / U29: when a reconciliation changed nothing, and how the settings are
 * laid out before and after there is output.
 */
import { describe, it, expect } from 'vitest';
import { isNoOpComparison, isNoOpReconciliation, reconcileLayout } from '../reconcileHelpers';

const base = { Total: [300, 330], A: [100, 110], B: [200, 220] };

describe('isNoOpReconciliation', () => {
  it('is true when every adjustment is exactly zero (bottom-up on a summed total)', () => {
    expect(isNoOpReconciliation({ base_forecasts: base, adjustment_magnitude: { Total: 0, A: 0, B: 0 } })).toBe(true);
  });

  it('treats floating-point residue of the MinT methods as zero', () => {
    expect(
      isNoOpReconciliation({ base_forecasts: base, adjustment_magnitude: { Total: 1.1e-13, A: 5e-14, B: 0 } }),
    ).toBe(true);
  });

  it('is false as soon as one series moved (top-down re-splitting the total)', () => {
    expect(
      isNoOpReconciliation({ base_forecasts: base, adjustment_magnitude: { Total: 0, A: 15.98, B: 15.98 } }),
    ).toBe(false);
  });

  it('is false for a small real adjustment and for a result with no series', () => {
    expect(isNoOpReconciliation({ base_forecasts: base, adjustment_magnitude: { Total: 0.001, A: 0, B: 0 } })).toBe(false);
    expect(isNoOpReconciliation({ base_forecasts: {}, adjustment_magnitude: {} })).toBe(false);
  });
});

describe('isNoOpComparison', () => {
  const still = { base_forecasts: base, reconciled_forecasts: base, adjustment_magnitude: { Total: 0, A: 0, B: 0 } };
  const moved = { ...still, adjustment_magnitude: { Total: 0, A: 16, B: 16 } };
  const shape = { is_coherent: true, coherence_score: 1, n_series: 3, n_bottom: 2, levels: [] };

  it('is true only when no compared method moved a series', () => {
    expect(
      isNoOpComparison({
        methods: ['bottom_up', 'mint_ols'],
        results: { bottom_up: { ...shape, ...still, method: 'bottom_up' }, mint_ols: { ...shape, ...still, method: 'mint_ols' } },
      }),
    ).toBe(true);
    expect(
      isNoOpComparison({
        methods: ['bottom_up', 'top_down'],
        results: { bottom_up: { ...shape, ...still, method: 'bottom_up' }, top_down: { ...shape, ...moved, method: 'top_down' } },
      }),
    ).toBe(false);
    expect(isNoOpComparison({ methods: [], results: {} })).toBe(false);
  });
});

describe('reconcileLayout', () => {
  it('gives the settings the full width, three fields across, before there is output', () => {
    const layout = reconcileLayout(false);
    expect(layout.wrapper).not.toContain('ipad-reconcile-split');
    expect(layout.fields).toContain('sm:grid-cols-3');
  });

  it('stacks the fields once the settings share the row with output', () => {
    const layout = reconcileLayout(true);
    expect(layout.wrapper).toContain('ipad-reconcile-split');
    expect(layout.fields).not.toContain('sm:grid-cols-3');
  });
});
