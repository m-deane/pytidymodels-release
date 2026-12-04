import { describe, expect, it } from 'vitest';
import { getTemplateById, WORKFLOW_TEMPLATES } from '../workflowTemplates';

describe('R15 curated workflow templates', () => {
  it('exposes Core tabular and Hybrid TS as one-click templates', () => {
    const core = getTemplateById('core-tabular');
    const hybrid = getTemplateById('hybrid-ts');
    expect(core).toBeDefined();
    expect(hybrid).toBeDefined();
    expect(WORKFLOW_TEMPLATES.filter((t) => t.id === 'core-tabular' || t.id === 'hybrid-ts')).toHaveLength(2);

    expect(core!.models.map((m) => `${m.type}:${m.engine}`)).toEqual([
      'linear_reg:sklearn',
      'boost_tree:xgboost',
      'boost_tree:lightgbm',
      'boost_tree:catboost',
      'rule_fit:imodels',
    ]);
    expect(core!.recipes[0].steps[0].columns).toBe('all_numeric_predictors');

    expect(hybrid!.models.map((m) => m.type)).toEqual([
      'lm_boost',
      'arima_boost',
      'lm_gam',
      'gam_boost',
    ]);
    expect(hybrid!.recipes[0].steps.map((s) => s.type)).toEqual(['step_lag', 'step_normalize']);
    expect(hybrid!.recipes[0].steps[0].columns).toBe('all_numeric');
    expect(hybrid!.recipes[0].steps[1].columns).toBe('all_numeric_predictors');
  });
});
