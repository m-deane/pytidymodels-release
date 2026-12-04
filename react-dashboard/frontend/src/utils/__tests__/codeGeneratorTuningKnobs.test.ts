import { describe, it, expect } from 'vitest';
import { generateTuning } from '../codeGenerator';

const base = {
  name: 'r', mode: 'cross', fitMode: 'standard', cvFolds: 5, tuningMethod: 'grid',
  tuningGridSize: 10, tuningMaxIterations: 25, metrics: ['rmse'], primaryMetric: 'rmse',
  parallelWorkers: 1, raceBurnIn: 4, raceConfidence: 0.05, raceMinMargin: 0.05,
  simAnnealRestart: true, simAnnealCooling: 0.9, geneticPopulationSize: 50,
  geneticCrossoverRate: 0.8, geneticMutationRate: 0.1, geneticEliteCount: 2,
  geneticSelection: 'tournament', geneticCrossover: 'uniform', useRawEvaluator: false,
} as never;
const models = [{
  type: 'linear_reg', name: 'LM', engine: 'sklearn', enabled: true,
  params: [{ name: 'penalty', value: undefined, tune: true, tuneRange: [0.001, 1] }],
}] as never;
const recipes = [{ name: 'R1', formula: 'y ~ .', steps: [] }] as never;
const gen = (over: Record<string, unknown>) =>
  generateTuning({ ...(base as object), ...over } as never, models, recipes).code;

describe('generateTuning — control kwargs match the py_tune Control dataclasses', () => {
  it('win/loss racing emits alpha, never the nonexistent min_margin', () => {
    const code = gen({ tuningMethod: 'race_win_loss', raceMinMargin: 0.1 });
    expect(code).toContain('RaceControl(alpha=0.1');
    expect(code).not.toContain('min_margin');
  });

  it('bayes emits the expert knobs only when set', () => {
    expect(gen({ tuningMethod: 'bayes' })).toContain('BayesControl(n_iter=25)');
    const code = gen({
      tuningMethod: 'bayes', bayesNInitial: 8, bayesAcquisition: 'ucb', bayesKappa: 1.5, bayesXi: 0.05, bayesNoImprove: 4,
    });
    expect(code).toContain("BayesControl(n_iter=25, n_initial=8, acquisition='ucb', kappa=1.5, xi=0.05, no_improve=4)");
  });

  it('sim_anneal emits restart_after / initial_temp / cooling_schedule', () => {
    const code = gen({
      tuningMethod: 'sim_anneal', simAnnealRestartAfter: 7, simAnnealInitialTemp: 2.5, simAnnealCoolingSchedule: 'linear',
    });
    expect(code).toContain('restart_after=7');
    expect(code).toContain('initial_temp=2.5');
    expect(code).toContain("cooling_schedule='linear'");
  });

  it('genetic emits no_improve / tournament_size / blend_alpha / mutation_scale', () => {
    const code = gen({
      tuningMethod: 'genetic', geneticNoImprove: 6, geneticTournamentSize: 5, geneticBlendAlpha: 0.3, geneticMutationScale: 0.4,
    });
    for (const s of ['no_improve=6', 'tournament_size=5', 'blend_alpha=0.3', 'mutation_scale=0.4']) {
      expect(code).toContain(s);
    }
  });
});
