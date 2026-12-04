/**
 * Regression: dynamic_reg (the time-varying-coefficient Bayesian DLM engine
 * added to py_parsnip) must be selectable in the dashboard's Time Series
 * category, matching the registration pattern already used for arima_reg/
 * poisson_bayes/logistic_bayes.
 */
import { describe, it, expect } from 'vitest';
import { ALL_MODELS, SELECTABLE_MODELS, getModelDefinition, getSelectableModelsByCategory } from '../modelDefinitions';

describe('dynamic_reg dashboard registration', () => {
  it('is present in the full catalog with the pymc engine', () => {
    const def = getModelDefinition('dynamic_reg');
    expect(def).toBeDefined();
    expect(def!.category).toBe('Time Series');
    expect(def!.mode).toBe('regression');
    expect(def!.defaultEngine).toBe('pymc');
    expect(def!.engines.some((e) => e.name === 'pymc')).toBe(true);
  });

  it('is selectable (not deprecated) and appears under Time Series', () => {
    expect(SELECTABLE_MODELS.some((m) => m.type === 'dynamic_reg')).toBe(true);
    const tsModels = getSelectableModelsByCategory('Time Series');
    expect(tsModels.find((m) => m.type === 'dynamic_reg')).toBeDefined();
  });

  it('exposes MCMC control params (draws/chains/tune/target_accept)', () => {
    const def = getModelDefinition('dynamic_reg');
    const paramNames = def!.params.map((p) => p.name);
    expect(paramNames).toEqual(expect.arrayContaining(['draws', 'chains', 'tune', 'target_accept']));
  });

  it('exposes DLM prior params (prior_coef_drift / prior_sigma)', () => {
    const def = getModelDefinition('dynamic_reg');
    const paramNames = def!.params.map((p) => p.name);
    expect(paramNames).toEqual(expect.arrayContaining(['prior_coef_drift', 'prior_sigma']));
  });

  it('is present in ALL_MODELS exactly once', () => {
    expect(ALL_MODELS.filter((m) => m.type === 'dynamic_reg')).toHaveLength(1);
  });
});
