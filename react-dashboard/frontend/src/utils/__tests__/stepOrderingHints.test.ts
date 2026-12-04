/**
 * ST3 tests — recipe pipeline STAGE MODEL + step-ordering hints.
 *
 * Generalizes the original M-P4-1 normalize ↔ feature-selection guidance into
 * a full pipeline stage model:
 *   impute → encode → ts → naomit → transform → select → reduce
 * Out-of-stage placement produces a clear, non-blocking hint on the offending
 * step card. The original normalize ↔ FS guidance is preserved as a case of
 * the model (transform→select boundary + a dedicated message for the
 * variance-sensitive FS steps).
 */
import { describe, it, expect } from 'vitest';
import {
  getStepOrderingHint,
  getStepStage,
  ORDERING_SENSITIVE_FS_STEPS,
  PIPELINE_STAGES,
} from '../stepOrderingHints';

describe('ST3: pipeline stage model', () => {
  it('defines stages in canonical execution order', () => {
    expect([...PIPELINE_STAGES]).toEqual([
      'impute',
      'encode',
      'ts',
      'naomit',
      'transform',
      'select',
      'reduce',
    ]);
  });

  it('maps representative steps to the right stage', () => {
    expect(getStepStage('step_impute_median')).toBe('impute');
    expect(getStepStage('step_indicate_na')).toBe('impute');
    expect(getStepStage('step_dummy')).toBe('encode');
    expect(getStepStage('step_target_encode')).toBe('encode');
    expect(getStepStage('step_lag')).toBe('ts');
    expect(getStepStage('step_rolling')).toBe('ts');
    expect(getStepStage('step_fourier')).toBe('ts');
    expect(getStepStage('step_date')).toBe('ts');
    expect(getStepStage('step_naomit')).toBe('naomit');
    expect(getStepStage('step_normalize')).toBe('transform');
    expect(getStepStage('step_boxcox')).toBe('transform');
    expect(getStepStage('step_vif')).toBe('select');
    expect(getStepStage('step_pca')).toBe('reduce');
    expect(getStepStage('step_pls')).toBe('reduce');
  });

  it('maps step_select_* generically to the select stage (covers new FS steps)', () => {
    expect(getStepStage('step_select_shap')).toBe('select');
    expect(getStepStage('step_select_lasso')).toBe('select');
    // A hypothetical brand-new FS step another agent adds:
    expect(getStepStage('step_select_some_new_method')).toBe('select');
    expect(getStepStage('step_filter_anova')).toBe('select');
    // Legacy short names with no select_/filter_ prefix:
    expect(getStepStage('step_boruta')).toBe('select');
    expect(getStepStage('step_mrmr')).toBe('select');
  });

  it('returns null stage for steps with no ordering opinion', () => {
    expect(getStepStage('step_mutate')).toBeNull();
    expect(getStepStage('step_arrange')).toBeNull();
    expect(getStepStage('step_macd')).toBeNull();
    expect(getStepStage('step_ratio')).toBeNull();
  });
});

describe('ST3: normalize ↔ feature-selection (preserved M-P4-1 case)', () => {
  it('includes the canonical FS step names', () => {
    expect(ORDERING_SENSITIVE_FS_STEPS.has('step_vif')).toBe(true);
    expect(ORDERING_SENSITIVE_FS_STEPS.has('step_boruta')).toBe(true);
    expect(ORDERING_SENSITIVE_FS_STEPS.has('step_rfe')).toBe(true);
    expect(ORDERING_SENSITIVE_FS_STEPS.has('step_pvalue')).toBe(true);
    expect(ORDERING_SENSITIVE_FS_STEPS.has('step_vip')).toBe(true);
  });

  it('returns null when only step_normalize is in the recipe', () => {
    expect(getStepOrderingHint('step_normalize', ['step_normalize'])).toBeNull();
    // dummy (encode) BEFORE normalize (transform) is in canonical order → no hint.
    expect(getStepOrderingHint('step_normalize', ['step_dummy', 'step_normalize'])).toBeNull();
  });

  it('returns null when only an FS step is in the recipe (no normalize)', () => {
    expect(getStepOrderingHint('step_vif', ['step_vif'])).toBeNull();
    // impute → select is in canonical order, so no out-of-stage hint either.
    expect(getStepOrderingHint('step_boruta', ['step_impute_median', 'step_boruta'])).toBeNull();
  });

  it('returns a hint for step_normalize when a sensitive FS step is present', () => {
    const hint = getStepOrderingHint('step_normalize', ['step_normalize', 'step_vif']);
    expect(hint).not.toBeNull();
    expect(hint!.message.toLowerCase()).toContain('order affects');
    expect(hint!.affects).toContain('step_vif');
  });

  it('returns a hint for step_vif when step_normalize is present', () => {
    const hint = getStepOrderingHint('step_vif', ['step_normalize', 'step_vif']);
    expect(hint).not.toBeNull();
    expect(hint!.message.toLowerCase()).toContain('order affects');
    expect(hint!.affects).toContain('step_normalize');
  });

  it('works symmetrically for step_boruta / step_rfe / step_pvalue / step_vip', () => {
    for (const fs of ['step_boruta', 'step_rfe', 'step_pvalue', 'step_vip']) {
      const hint = getStepOrderingHint(fs, ['step_normalize', fs]);
      expect(hint).not.toBeNull();
    }
  });

  it('multiple FS steps: hint on normalize lists all affected FS types', () => {
    const hint = getStepOrderingHint(
      'step_normalize',
      ['step_normalize', 'step_vif', 'step_boruta', 'step_rfe'],
    );
    expect(hint).not.toBeNull();
    expect(hint!.affects.sort()).toEqual(['step_boruta', 'step_rfe', 'step_vif']);
  });
});

describe('ST3: general out-of-stage detection', () => {
  it('no hint for an in-canonical-order recipe', () => {
    const order = [
      'step_impute_median',
      'step_dummy',
      'step_lag',
      'step_naomit',
      'step_pca',
    ];
    for (let i = 0; i < order.length; i++) {
      expect(getStepOrderingHint(i, order)).toBeNull();
    }
  });

  it('flags naomit placed BEFORE the lag steps that create NaNs', () => {
    const order = ['step_naomit', 'step_lag', 'step_rolling'];
    const hint = getStepOrderingHint('step_naomit', order);
    expect(hint).not.toBeNull();
    expect(hint!.message.toLowerCase()).toContain('naomit');
    expect(hint!.message.toLowerCase()).toContain('after');
    expect(hint!.affects).toContain('step_lag');
  });

  it('flags the lag step symmetrically when naomit precedes it', () => {
    const order = ['step_naomit', 'step_lag'];
    const lagHint = getStepOrderingHint('step_lag', order);
    expect(lagHint).not.toBeNull();
    expect(lagHint!.affects).toContain('step_naomit');
  });

  it('flags a select step placed BEFORE a transform step', () => {
    // step_corr is a select-stage step; step_log is a transform-stage step.
    const order = ['step_corr', 'step_log'];
    const hint = getStepOrderingHint('step_corr', order);
    expect(hint).not.toBeNull();
    expect(hint!.message.toLowerCase()).toContain('out of stage');
    expect(hint!.affects).toContain('step_log');
  });

  it('flags a reduce step placed before selection', () => {
    const order = ['step_pca', 'step_corr'];
    const hint = getStepOrderingHint('step_pca', order);
    expect(hint).not.toBeNull();
    expect(hint!.affects).toContain('step_corr');
  });

  it('flags an impute step placed after naomit', () => {
    const order = ['step_naomit', 'step_impute_median'];
    const hint = getStepOrderingHint('step_impute_median', order);
    expect(hint).not.toBeNull();
    expect(hint!.message.toLowerCase()).toContain('out of stage');
    expect(hint!.affects).toContain('step_naomit');
  });

  it('does not flag steps with no ordering opinion', () => {
    expect(
      getStepOrderingHint('step_mutate', ['step_pca', 'step_mutate', 'step_corr']),
    ).toBeNull();
    expect(
      getStepOrderingHint('step_macd', ['step_normalize', 'step_macd', 'step_vif']),
    ).toBeNull();
  });

  it('supports the index calling convention (duplicate step types)', () => {
    // Two lag steps; only ordering relative to naomit matters.
    const order = ['step_lag', 'step_naomit', 'step_lag'];
    // index 0 lag is before naomit → in order, no hint.
    expect(getStepOrderingHint(0, order)).toBeNull();
    // index 2 lag is after naomit → out of stage.
    const hint = getStepOrderingHint(2, order);
    expect(hint).not.toBeNull();
    expect(hint!.affects).toContain('step_naomit');
  });

  it('is advisory-only: never throws and always returns hint|null', () => {
    const order = ['step_naomit', 'step_lag', 'step_normalize', 'step_vif', 'step_pca'];
    for (let i = 0; i < order.length; i++) {
      const h = getStepOrderingHint(i, order);
      expect(h === null || typeof h.message === 'string').toBe(true);
    }
    // Unknown / empty inputs return null rather than throwing.
    expect(getStepOrderingHint('step_unknown_xyz', ['step_unknown_xyz'])).toBeNull();
    expect(getStepOrderingHint(99, order)).toBeNull();
  });
});
