import { beforeEach, describe, expect, it } from 'vitest';
import {
  DEFAULT_FORECAST_SESSION,
  applyRetainedValues,
  resetScenarioSessions,
  scoringKey,
  selectionKey,
  useScenarioSessionStore,
} from '../scenarioSessionStore';

describe('scenario session store', () => {
  beforeEach(() => resetScenarioSessions());

  it('keeps a forecast session per run and leaves other runs alone', () => {
    const { patchForecast } = useScenarioSessionStore.getState();
    patchForecast('job-a', { horizon: '24', newDataFileName: 'future.csv' });
    patchForecast('job-a', { coverage: '0.9' });
    const state = useScenarioSessionStore.getState();
    expect(state.forecast['job-a']).toEqual({
      ...DEFAULT_FORECAST_SESSION,
      horizon: '24',
      newDataFileName: 'future.csv',
      coverage: '0.9',
    });
    expect(state.forecast['job-b']).toBeUndefined();
  });

  it('keeps only the What-If values that differ, per run, model and group', () => {
    const store = useScenarioSessionStore.getState();
    const italy = scoringKey('job-a', 'lm', 'Italy');
    const pooled = scoringKey('job-a', 'lm');
    store.setWhatIfValue(italy, 'brent', 80);
    store.setWhatIfValue(italy, 'wti', 70);
    store.clearWhatIfValue(italy, 'wti');
    expect(useScenarioSessionStore.getState().whatIf[italy]).toEqual({ brent: 80 });
    expect(useScenarioSessionStore.getState().whatIf[pooled]).toBeUndefined();
    store.clearWhatIf(italy);
    expect(useScenarioSessionStore.getState().whatIf[italy]).toBeUndefined();
  });

  it('keeps the What-If and Optimise selections apart', () => {
    const store = useScenarioSessionStore.getState();
    store.patchSelection('whatif', 'job-a', { modelId: 'lm' });
    store.patchSelection('optimise', 'job-a', { modelId: 'tree', group: 'Italy' });
    const { selection } = useScenarioSessionStore.getState();
    expect(selection[selectionKey('whatif', 'job-a')]).toEqual({ modelId: 'lm' });
    expect(selection[selectionKey('optimise', 'job-a')]).toEqual({ modelId: 'tree', group: 'Italy' });
  });

  it('is not written to browser storage', () => {
    useScenarioSessionStore.getState().patchForecast('job-a', { horizon: '24' });
    expect(window.localStorage.length).toBe(0);
    expect('persist' in useScenarioSessionStore).toBe(false);
  });
});

describe('applyRetainedValues', () => {
  it('lays kept changes over the baseline', () => {
    expect(applyRetainedValues({ brent: 75.12, wti: 60 }, { brent: 80.27 })).toEqual({
      brent: 80.27,
      wti: 60,
    });
  });

  it('drops a kept value for a feature the model does not have', () => {
    expect(applyRetainedValues({ brent: 75 }, { gone: 1 })).toEqual({ brent: 75 });
  });

  it('returns the baseline when nothing was kept', () => {
    const defaults = { brent: 75 };
    const values = applyRetainedValues(defaults, undefined);
    expect(values).toEqual(defaults);
    expect(values).not.toBe(defaults);
  });
});
