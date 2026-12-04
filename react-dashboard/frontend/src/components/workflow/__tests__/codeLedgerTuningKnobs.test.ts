/**
 * #382 follow-up: both code-ledger parsers (fenced JSON and generated Python)
 * must restore the 12 expert tuning knobs, keep unset ones unset, and reject
 * malformed values.
 */
import { describe, it, expect } from 'vitest';
import { serializeConfig, parseConfigBlock, pickLedgerConfig } from '../codeLedgerParser';
import { generateLedgerScript, parseGeneratedCode } from '../codeLedgerPyParser';
import { useWorkflowStore, type WorkflowSetConfig } from '../../../store/workflowStore';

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

function cfgWith(wfs: Partial<WorkflowSetConfig>) {
  const base = pickLedgerConfig(useWorkflowStore.getState());
  return { ...base, workflowSetConfig: { ...base.workflowSetConfig, ...wfs } };
}

const flavours = [
  ['JSON block', (c: ReturnType<typeof cfgWith>) => parseConfigBlock(serializeConfig(c))],
  ['Python script', (c: ReturnType<typeof cfgWith>) => parseGeneratedCode(generateLedgerScript(c))],
] as const;

describe.each(flavours)('%s ledger tuning knobs', (_name, roundTrip) => {
  it('restores every set knob (genetic tournament size 5)', () => {
    const cfg = cfgWith(SET_VALUES);
    const res = roundTrip(cfg);
    expect(res.ok).toBe(true);
    if (!res.ok) return;
    expect(res.config.workflowSetConfig.geneticTournamentSize).toBe(5);
    for (const k of KNOBS) expect(res.config.workflowSetConfig[k]).toEqual(SET_VALUES[k]);
    expect(res.config).toEqual(JSON.parse(JSON.stringify(cfg)));
  });

  it('keeps unset knobs unset (not 0)', () => {
    const res = roundTrip(cfgWith({}));
    expect(res.ok).toBe(true);
    if (!res.ok) return;
    for (const k of KNOBS) expect(res.config.workflowSetConfig[k]).toBeUndefined();
  });

  it('restores a partial set without inventing the rest', () => {
    const res = roundTrip(cfgWith({ geneticTournamentSize: 3, bayesXi: 0 }));
    expect(res.ok).toBe(true);
    if (!res.ok) return;
    expect(res.config.workflowSetConfig.geneticTournamentSize).toBe(3);
    expect(res.config.workflowSetConfig.bayesXi).toBe(0);
    expect(res.config.workflowSetConfig.geneticBlendAlpha).toBeUndefined();
  });
});

describe('ledger rejects malformed knob values', () => {
  it('JSON: out-of-range tournament size is rejected', () => {
    const text = serializeConfig(cfgWith({ geneticTournamentSize: 0 }));
    expect(parseConfigBlock(text).ok).toBe(false);
  });
  it('JSON: unknown acquisition is rejected', () => {
    const text = serializeConfig(cfgWith({ bayesAcquisition: 'bogus' as never }));
    expect(parseConfigBlock(text).ok).toBe(false);
  });
  it('Python: out-of-range kappa is rejected', () => {
    const src = generateLedgerScript(cfgWith({ bayesKappa: 2 })).replace('bayesKappa=2', 'bayesKappa=-2');
    expect(parseGeneratedCode(src).ok).toBe(false);
  });
  it('Python: unknown cooling schedule is rejected', () => {
    const src = generateLedgerScript(cfgWith({ simAnnealCoolingSchedule: 'linear' }))
      .replace("'linear'", "'cubic'").replace('"linear"', '"cubic"');
    expect(parseGeneratedCode(src).ok).toBe(false);
  });
});
