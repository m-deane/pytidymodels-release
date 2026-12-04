/**
 * Round-2: the expert tuning knobs set in the store reach the request's
 * `tuning` block under the snake_case keys the backend TuningConfig declares,
 * and are omitted when unset (backend then keeps library defaults).
 */
import { describe, it, expect } from 'vitest';
import { convertToAPIConfig, type GenerationConfig } from '../workflowExecutionService';
import type { DataConfig, WorkflowSetConfig } from '../../store/workflowStore';

const dataConfig = {
  selectedFileId: 'f',
  columnRoles: [{ column: 'y', role: 'outcome' }],
  dateColumn: 'date',
  outcomeColumn: 'y',
  groupColumn: null,
  excludedGroups: [],
  trainTestSplit: 0.8,
  splitType: 'time',
  nanHandling: { enabled: false },
} as unknown as DataConfig;

function tuning(overrides: Record<string, unknown>) {
  const workflowSetConfig = {
    name: 'r', mode: 'cross', fitMode: 'standard', cvFolds: 5, tuningMethod: 'bayes',
    metrics: ['rmse'], primaryMetric: 'rmse', ...overrides,
  } as unknown as WorkflowSetConfig;
  const config = {
    dataConfig, recipes: [], models: [], workflowSetConfig, parsedData: null, fileId: 'f',
  } as unknown as GenerationConfig;
  return convertToAPIConfig(config).tuning as Record<string, unknown>;
}

describe('convertToAPIConfig — expert tuning knobs', () => {
  it('serializes every knob under the backend key', () => {
    const t = tuning({
      bayesNInitial: 8, bayesAcquisition: 'ucb', bayesKappa: 1.5, bayesXi: 0.05, bayesNoImprove: 4,
      simAnnealRestartAfter: 7, simAnnealInitialTemp: 2.5, simAnnealCoolingSchedule: 'linear',
      geneticNoImprove: 6, geneticTournamentSize: 5, geneticBlendAlpha: 0.3, geneticMutationScale: 0.4,
    });
    expect(t).toMatchObject({
      bayes_n_initial: 8, bayes_acquisition: 'ucb', bayes_kappa: 1.5, bayes_xi: 0.05, bayes_no_improve: 4,
      sim_anneal_restart_after: 7, sim_anneal_initial_temp: 2.5, sim_anneal_cooling_schedule: 'linear',
      genetic_no_improve: 6, genetic_tournament_size: 5, genetic_blend_alpha: 0.3, genetic_mutation_scale: 0.4,
    });
  });

  it('omits unset knobs so the backend keeps library defaults', () => {
    const t = tuning({});
    for (const k of [
      'bayes_n_initial', 'bayes_acquisition', 'bayes_kappa', 'bayes_xi', 'bayes_no_improve',
      'sim_anneal_restart_after', 'sim_anneal_initial_temp', 'sim_anneal_cooling_schedule',
      'genetic_no_improve', 'genetic_tournament_size', 'genetic_blend_alpha', 'genetic_mutation_scale',
    ]) {
      expect(JSON.parse(JSON.stringify(t))).not.toHaveProperty(k);
    }
  });
});
