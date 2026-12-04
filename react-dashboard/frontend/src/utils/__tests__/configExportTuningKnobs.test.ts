/**
 * #382 follow-up: config export -> import must round-trip the 12 expert tuning
 * knobs, keep unset knobs unset (library default), and drop invalid values
 * rather than turning them into 0 or garbage.
 */
import { describe, it, expect } from 'vitest';
import { exportConfig, configToJson, parseConfig } from '../configExport';
import { useWorkflowStore, type WorkflowSetConfig } from '../../store/workflowStore';

const KNOBS = [
  'bayesNInitial', 'bayesAcquisition', 'bayesKappa', 'bayesXi', 'bayesNoImprove',
  'simAnnealRestartAfter', 'simAnnealInitialTemp', 'simAnnealCoolingSchedule',
  'geneticNoImprove', 'geneticTournamentSize', 'geneticBlendAlpha', 'geneticMutationScale',
] as const;

const SET_VALUES: Partial<WorkflowSetConfig> = {
  bayesNInitial: 7,
  bayesAcquisition: 'ucb',
  bayesKappa: 2.5,
  bayesXi: 0.05,
  bayesNoImprove: 6,
  simAnnealRestartAfter: 12,
  simAnnealInitialTemp: 1.5,
  simAnnealCoolingSchedule: 'logarithmic',
  geneticNoImprove: 8,
  geneticTournamentSize: 5,
  geneticBlendAlpha: 0.3,
  geneticMutationScale: 0.2,
};

function roundTrip(wfs: Partial<WorkflowSetConfig>) {
  const s = useWorkflowStore.getState();
  const exported = exportConfig({
    recipes: s.recipes,
    models: s.models,
    workflowSetConfig: { ...s.workflowSetConfig, ...wfs },
    cvConfig: { method: 'vfold_cv', params: { v: 5 } },
    timeSeriesSplitConfig: s.timeSeriesSplitConfig,
    conformalConfig: s.conformalConfig,
    metricWeights: { rmse: 50, rsq: 30, mae: 20 },
  });
  return parseConfig(configToJson(exported));
}

describe('configExport round-trips the 12 expert tuning knobs', () => {
  it('restores every set knob exactly (e.g. genetic tournament size 5)', () => {
    const res = roundTrip(SET_VALUES);
    expect(res.success).toBe(true);
    const w = res.config!.workflowSetConfig;
    expect(w.geneticTournamentSize).toBe(5);
    for (const k of KNOBS) expect(w[k]).toEqual(SET_VALUES[k]);
  });

  it('keeps unset knobs undefined, not 0', () => {
    const res = roundTrip({});
    const w = res.config!.workflowSetConfig;
    for (const k of KNOBS) expect(w[k]).toBeUndefined();
  });

  it('drops invalid knob values instead of coercing them', () => {
    const res = parseConfig(JSON.stringify({
      recipes: [], models: [],
      workflowSetConfig: {
        bayesNInitial: 0, bayesAcquisition: 'bogus', bayesKappa: -1, bayesXi: 'x',
        bayesNoImprove: 1.5, simAnnealRestartAfter: 0, simAnnealInitialTemp: 0,
        simAnnealCoolingSchedule: 'cubic', geneticNoImprove: null,
        geneticTournamentSize: 2.5, geneticBlendAlpha: -0.1, geneticMutationScale: 0,
      },
    }));
    expect(res.success).toBe(true);
    const w = res.config!.workflowSetConfig;
    for (const k of KNOBS) expect(w[k]).toBeUndefined();
  });

  it('accepts boundary values (xi = 0, blend alpha = 0)', () => {
    const w = roundTrip({ bayesXi: 0, geneticBlendAlpha: 0 }).config!.workflowSetConfig;
    expect(w.bayesXi).toBe(0);
    expect(w.geneticBlendAlpha).toBe(0);
  });
});
