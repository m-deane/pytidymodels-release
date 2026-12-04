/**
 * GAP-05 regression test — `step_select_genetic_rl` (RL-guided GA, notebook 09)
 * must be present in the dashboard recipe catalog with a usable parameter shape.
 */
import { describe, it, expect } from 'vitest';
import { ALL_STEPS, getStepDefinition } from '../recipeSteps';

describe('GAP-05: step_select_genetic_rl in recipe catalog', () => {
  it('exposes step_select_genetic_rl as a Feature Selection step', () => {
    const def = getStepDefinition('step_select_genetic_rl');
    expect(def).toBeDefined();
    expect(def!.category).toBe('Feature Selection');
    expect(def!.supervised).toBe(true);
  });

  it('requires an outcome and carries the core GA + RL params', () => {
    const def = getStepDefinition('step_select_genetic_rl')!;
    const paramNames = def.params.map((p) => p.name);

    // Required outcome for the wrapped GA fitness evaluation.
    const outcome = def.params.find((p) => p.name === 'outcome');
    expect(outcome).toBeDefined();
    expect(outcome!.required).toBe(true);

    // GA params (forwarded to StepSelectGeneticAlgorithm via ga_config).
    expect(paramNames).toContain('population_size');
    expect(paramNames).toContain('generations');

    // RL-specific params matching genetic_rl_selection.py.
    expect(paramNames).toContain('rl_offline_algorithm');
    expect(paramNames).toContain('rl_offline_train');
    expect(paramNames).toContain('rl_importance_method');
  });

  it('offline RL algorithm options match the Python contract (cql/iql/bc)', () => {
    const def = getStepDefinition('step_select_genetic_rl')!;
    const algo = def.params.find((p) => p.name === 'rl_offline_algorithm')!;
    const values = (algo.options ?? []).map((o) => o.value);
    expect(values).toEqual(['cql', 'iql', 'bc']);
  });

  it('is registered exactly once (no duplicate catalog entry)', () => {
    const matches = ALL_STEPS.filter((s) => s.type === 'step_select_genetic_rl');
    expect(matches).toHaveLength(1);
  });
});
