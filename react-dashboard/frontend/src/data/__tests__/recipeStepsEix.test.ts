/**
 * step_eix is selectable: the executor fits its booster inside prep on the
 * training split (StepEIX fit_in_prep=True), so the catalog entry is no
 * longer "[Not available]".
 */
import { describe, it, expect } from 'vitest';
import { getStepDefinition } from '../recipeSteps';

describe('step_eix catalog entry', () => {
  const step = getStepDefinition('step_eix');

  it('is defined, enabled and supervised', () => {
    expect(step).toBeDefined();
    expect(step!.disabled).toBeFalsy();
    expect(step!.supervised).toBe(true);
    expect(step!.description).not.toContain('[Not available]');
  });

  it('exposes the booster and EIX params with the documented defaults', () => {
    const byName = Object.fromEntries(step!.params.map(p => [p.name, p]));
    for (const n of ['engine', 'trees', 'tree_depth', 'option', 'top_n', 'min_gain',
      'create_interactions', 'keep_original_cols']) {
      expect(byName[n], `${n} param`).toBeDefined();
    }
    expect(byName.engine.default).toBe('xgboost');
    expect(byName.trees.default).toBe(50);
    expect(byName.tree_depth.default).toBe(3);
    expect(byName.keep_original_cols.default).toBe(false);
  });
});
