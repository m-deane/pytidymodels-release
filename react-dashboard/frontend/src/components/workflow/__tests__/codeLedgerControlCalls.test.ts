/**
 * The Python ledger parser must read back the control calls that
 * utils/codeGenerator.ts itself emits (BayesControl / RaceControl /
 * SimAnnealControl / GeneticControl) into the same store fields the
 * `wf_set.set(...)` lines feed. Unset kwargs stay unset; malformed values and
 * contradictory/duplicate declarations are rejected.
 */
import { describe, it, expect } from 'vitest';
import { pickLedgerConfig } from '../codeLedgerParser';
import {
  generateLedgerScript,
  parseGeneratedCode,
  PY_LEDGER_FENCE_CLOSE,
} from '../codeLedgerPyParser';
import { generateTuning } from '../../../utils/codeGenerator';
import { useWorkflowStore, type WorkflowSetConfig, type ModelConfig } from '../../../store/workflowStore';

const OPTIONAL_KNOBS = [
  'bayesNInitial', 'bayesAcquisition', 'bayesKappa', 'bayesXi', 'bayesNoImprove',
  'simAnnealRestartAfter', 'simAnnealInitialTemp', 'simAnnealCoolingSchedule',
  'geneticNoImprove', 'geneticTournamentSize', 'geneticBlendAlpha', 'geneticMutationScale',
] as const;

const TUNED_MODEL = {
  id: 'm1',
  name: 'ridge',
  type: 'linear_reg',
  engine: 'sklearn',
  enabled: true,
  params: [{ name: 'penalty', value: 0.1, tune: true }],
} as unknown as ModelConfig;

function baseCfg(wfs: Partial<WorkflowSetConfig>) {
  const base = pickLedgerConfig(useWorkflowStore.getState());
  return { ...base, workflowSetConfig: { ...base.workflowSetConfig, ...wfs } };
}

/** codeGenerator's own `control = ...Control(...)` line for a config. */
function generatorControlLine(wfs: WorkflowSetConfig): string {
  const code = generateTuning(wfs, [TUNED_MODEL], []).code;
  const m = /^control = \w+Control\(.*\)$/m.exec(code);
  if (!m) throw new Error('codeGenerator emitted no control line:\n' + code);
  return m[0];
}

/**
 * Ledger script whose wf_set lines carry the NON-optional fields only (the
 * optional knobs are stripped), with the generator's control line spliced in.
 */
function scriptWithGeneratorControl(cfg: ReturnType<typeof baseCfg>, controlLine: string) {
  const stripped = { ...cfg.workflowSetConfig } as Record<string, unknown>;
  for (const k of OPTIONAL_KNOBS) delete stripped[k];
  const script = generateLedgerScript({
    ...cfg,
    workflowSetConfig: stripped as unknown as WorkflowSetConfig,
  });
  return script.replace(PY_LEDGER_FENCE_CLOSE, `${controlLine}\n${PY_LEDGER_FENCE_CLOSE}`);
}

const ALL_SET: Record<string, Partial<WorkflowSetConfig>> = {
  bayes: {
    tuningMaxIterations: 33,
    bayesNInitial: 7, bayesAcquisition: 'ucb', bayesKappa: 2.5, bayesXi: 0.05, bayesNoImprove: 6,
  },
  race_anova: { raceBurnIn: 9, raceConfidence: 0.07 },
  race_win_loss: { raceBurnIn: 6, raceMinMargin: 0.02 },
  sim_anneal: {
    simAnnealRestart: true, simAnnealRestartAfter: 12, simAnnealInitialTemp: 1.5,
    simAnnealCoolingSchedule: 'logarithmic', simAnnealCooling: 0.8,
  },
  genetic: {
    tuningMaxIterations: 31, geneticPopulationSize: 64, geneticCrossoverRate: 0.7,
    geneticMutationRate: 0.2, geneticEliteCount: 3, geneticSelection: 'rank',
    geneticCrossover: 'blend', geneticNoImprove: 8, geneticTournamentSize: 5,
    geneticBlendAlpha: 0.3, geneticMutationScale: 0.25,
  },
};

describe('codeGenerator control calls round-trip through the Python parser', () => {
  for (const [method, values] of Object.entries(ALL_SET)) {
    it(`${method}: every value restored`, () => {
      const cfg = baseCfg({ tuningMethod: method as WorkflowSetConfig['tuningMethod'], ...values });
      const line = generatorControlLine(cfg.workflowSetConfig);
      const res = parseGeneratedCode(scriptWithGeneratorControl(cfg, line));
      expect(res.ok, res.ok ? '' : `${res.error} (line ${res.line})`).toBe(true);
      if (!res.ok) return;
      for (const [k, v] of Object.entries(values)) {
        expect((res.config.workflowSetConfig as unknown as Record<string, unknown>)[k], k).toEqual(v);
      }
    });
  }

  it('none set: control with only defaults restores nothing', () => {
    for (const method of ['bayes', 'race_anova', 'sim_anneal', 'genetic'] as const) {
      const cfg = baseCfg({ tuningMethod: method });
      const line = generatorControlLine(cfg.workflowSetConfig);
      const res = parseGeneratedCode(scriptWithGeneratorControl(cfg, line));
      expect(res.ok, res.ok ? '' : `${method}: ${res.error}`).toBe(true);
      if (!res.ok) return;
      for (const k of OPTIONAL_KNOBS) {
        expect(res.config.workflowSetConfig[k], `${method}.${k}`).toBeUndefined();
      }
    }
  });

  it('sim_anneal restart_after=None sets simAnnealRestart false', () => {
    const cfg = baseCfg({ tuningMethod: 'sim_anneal', simAnnealRestart: false });
    const line = generatorControlLine(cfg.workflowSetConfig);
    expect(line).toContain('restart_after=None');
    const res = parseGeneratedCode(scriptWithGeneratorControl(cfg, line));
    expect(res.ok).toBe(true);
    if (!res.ok) return;
    expect(res.config.workflowSetConfig.simAnnealRestart).toBe(false);
    expect(res.config.workflowSetConfig.simAnnealRestartAfter).toBeUndefined();
  });
});

describe('control call rejections', () => {
  const cfg = baseCfg({ tuningMethod: 'genetic' });
  const script = (line: string) => scriptWithGeneratorControl(cfg, line);

  it('malformed value: tournament_size=0', () => {
    const r = parseGeneratedCode(script('control = GeneticControl(tournament_size=0, verbose=True)'));
    expect(r.ok).toBe(false);
  });
  it('malformed value: non-integer tournament_size', () => {
    expect(parseGeneratedCode(script('control = GeneticControl(tournament_size=2.5)')).ok).toBe(false);
  });
  it('wrong type: acquisition number', () => {
    const c = baseCfg({ tuningMethod: 'bayes' });
    expect(parseGeneratedCode(scriptWithGeneratorControl(c, 'control = BayesControl(n_iter=5, acquisition=3)')).ok).toBe(false);
  });
  it('unknown kwarg', () => {
    const r = parseGeneratedCode(script('control = GeneticControl(bogus=1)'));
    expect(r.ok).toBe(false);
    if (!r.ok) expect(r.error).toMatch(/bogus/);
  });
  it('control kind that does not match the tuning method', () => {
    expect(parseGeneratedCode(script('control = BayesControl(n_iter=5)')).ok).toBe(false);
  });
  it('RaceControl alpha out of range', () => {
    const c = baseCfg({ tuningMethod: 'race_anova' });
    expect(parseGeneratedCode(scriptWithGeneratorControl(c, 'control = RaceControl(alpha=1.5, verbose=True)')).ok).toBe(false);
  });
  it('two control lines are rejected', () => {
    const s = script('control = GeneticControl(tournament_size=3)').replace(
      PY_LEDGER_FENCE_CLOSE,
      `control = GeneticControl(tournament_size=3)\n${PY_LEDGER_FENCE_CLOSE}`
    );
    expect(parseGeneratedCode(s).ok).toBe(false);
  });
  it('control contradicting an explicit wf_set value is rejected', () => {
    const c = baseCfg({ tuningMethod: 'genetic', geneticTournamentSize: 4 });
    const s = generateLedgerScript(c).replace(
      PY_LEDGER_FENCE_CLOSE,
      `control = GeneticControl(tournament_size=5)\n${PY_LEDGER_FENCE_CLOSE}`
    );
    expect(parseGeneratedCode(s).ok).toBe(false);
  });
  it('control agreeing with wf_set value is accepted', () => {
    const c = baseCfg({ tuningMethod: 'genetic', geneticTournamentSize: 4 });
    const s = generateLedgerScript(c).replace(
      PY_LEDGER_FENCE_CLOSE,
      `control = GeneticControl(tournament_size=4)\n${PY_LEDGER_FENCE_CLOSE}`
    );
    expect(parseGeneratedCode(s).ok).toBe(true);
  });
});
