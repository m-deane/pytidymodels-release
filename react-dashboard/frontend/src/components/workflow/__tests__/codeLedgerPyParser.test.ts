/**
 * C1 — TRUE two-way Code Ledger Python parser acceptance (R6 / CT-1).
 *
 * This suite gates the per-binding parser that maps GENERATED py-tidymodels
 * Python back into the workflow config. It pins the same three load-bearing
 * guarantees the JSON path upholds, but for the Python surface:
 *
 *   1. ROUND-TRIP: parseGeneratedCode(generateLedgerScript(x)).config
 *      deep-equals x, across ≥6 varied configs.
 *   2. REJECT, never partial-apply: malformed / unknown / out-of-range /
 *      truncated Python -> {ok:false} with the offending line; applying it
 *      must NOT mutate the store (byte-identical). Uses the SAME setters the
 *      component's Apply uses — no second write path.
 *   3. NEVER eval: a malicious body is rejected as unrecognized statements and
 *      is NEVER executed (tripwire proves no side effect ran).
 */
import { describe, it, expect, beforeEach } from 'vitest';
import {
  generateLedgerScript,
  parseGeneratedCode,
  PY_LEDGER_FENCE_OPEN,
  PY_LEDGER_FENCE_CLOSE,
  PY_LEDGER_VERSION,
} from '../codeLedgerPyParser';
import { pickLedgerConfig, type LedgerConfig } from '../codeLedgerParser';
import {
  useWorkflowStore,
  type RecipeConfig,
  type ModelConfig,
  type WorkflowSetConfig,
  type ConformalConfig,
  type TimeSeriesSplitConfig,
} from '../../../store/workflowStore';

// ============================================
// Fixtures
// ============================================

function buildLedgerConfig(over: Partial<LedgerConfig> = {}): LedgerConfig {
  const s = useWorkflowStore.getState();
  return {
    ...pickLedgerConfig(s),
    ...over,
  };
}

const VERSION_LINE = `# ledger-version: ${PY_LEDGER_VERSION}`;

const RECIPE_A: RecipeConfig = {
  id: 'recipe-1',
  name: 'Lag recipe',
  formula: 'sales ~ .',
  steps: [
    {
      id: 'step-1',
      type: 'step_lag',
      name: 'Lag',
      category: 'timeseries',
      columns: 'all_numeric',
      params: { lags: [1, 7, 14] },
      enabled: true,
    },
    {
      id: 'step-2',
      type: 'step_normalize',
      name: 'Normalize',
      category: 'transform',
      columns: ['x1', 'x2'],
      params: {},
      enabled: true,
    },
    {
      id: 'step-3',
      type: 'step_rolling',
      name: 'Rolling',
      category: 'timeseries',
      columns: 'all_numeric_predictors',
      params: { stats: ['mean', 'std'], window: 7, center: false, label: 'roll' },
      enabled: false,
    },
  ],
};

const RECIPE_B: RecipeConfig = {
  id: 'recipe-2',
  name: 'Plain recipe',
  formula: 'sales ~ x1 + x2',
  steps: [],
};

const MODEL_LINEAR: ModelConfig = {
  id: 'model-1',
  name: 'Linear Regression',
  type: 'linear_reg',
  engine: 'sklearn',
  params: [],
  enabled: true,
};

const MODEL_XGB_TUNED: ModelConfig = {
  id: 'model-2',
  name: 'XGBoost',
  type: 'boost_tree',
  engine: 'xgboost',
  params: [
    { name: 'tree_depth', value: 6, tune: true, tuneRange: [3, 10], tuneScale: 'linear' },
    { name: 'learn_rate', value: 0.1, tune: true, tuneRange: [0.01, 0.3], tuneScale: 'log' },
    { name: 'trees', value: 500, tune: false },
    { name: 'objective', value: 'reg:squarederror', tune: false },
    { name: 'use_label_encoder', value: false, tune: false },
    { name: 'monotone', value: null, tune: false },
  ],
  enabled: true,
};

beforeEach(() => {
  useWorkflowStore.getState().resetWorkflow();
});

// ============================================
// 1. Round-trip (≥6 varied configs)
// ============================================

describe('round-trip: parseGeneratedCode(generateLedgerScript(x)) deep-equals x', () => {
  it('config #1: default store config', () => {
    const cfg = buildLedgerConfig();
    const res = parseGeneratedCode(generateLedgerScript(cfg));
    expect(res.ok).toBe(true);
    if (res.ok) expect(res.config).toEqual(cfg);
  });

  it('config #2: multi-recipe (incl. disabled step + nested params), tuning OFF', () => {
    const cfg = buildLedgerConfig({
      recipes: [RECIPE_A, RECIPE_B],
      models: [MODEL_LINEAR],
      workflowSetConfig: {
        ...useWorkflowStore.getState().workflowSetConfig,
        tuningMethod: 'none',
      } as WorkflowSetConfig,
    });
    const res = parseGeneratedCode(generateLedgerScript(cfg));
    expect(res.ok).toBe(true);
    if (res.ok) expect(res.config).toEqual(cfg);
  });

  it('config #3: multi-model, grid tuning, tuned params with ranges/scales + odd param values', () => {
    const cfg = buildLedgerConfig({
      recipes: [RECIPE_A, RECIPE_B],
      models: [MODEL_LINEAR, MODEL_XGB_TUNED],
      workflowSetConfig: {
        ...useWorkflowStore.getState().workflowSetConfig,
        tuningMethod: 'grid',
        tuningGridSize: 12,
        cvFolds: 4,
      } as WorkflowSetConfig,
    });
    const res = parseGeneratedCode(generateLedgerScript(cfg));
    expect(res.ok).toBe(true);
    if (res.ok) expect(res.config).toEqual(cfg);
  });

  it('config #4: bayes tuning + conformal enabled + explicit-date TS split with optional units/dates', () => {
    const cfg = buildLedgerConfig({
      models: [MODEL_XGB_TUNED],
      workflowSetConfig: {
        ...useWorkflowStore.getState().workflowSetConfig,
        tuningMethod: 'bayes',
        tuningMaxIterations: 30,
      } as WorkflowSetConfig,
      conformalConfig: {
        enabled: true,
        method: 'auto',
        alpha: 0.1,
        symmetry: false,
      } as ConformalConfig,
      timeSeriesSplitConfig: {
        ...useWorkflowStore.getState().timeSeriesSplitConfig,
        useExplicitDates: true,
        trainStartDate: '2020-01-01',
        trainEndDate: '2022-12-31',
        testStartDate: '2023-01-01',
        testEndDate: '2023-12-31',
        initialUnit: 'years',
        assessUnit: 'months',
        skipUnit: 'weeks',
        autoDetectedUnit: 'business-daily',
        detectedFrequencyLabel: 'Business daily',
        frequencyOverride: true,
        cvDetailCollapsed: false,
      } as TimeSeriesSplitConfig,
    });
    const res = parseGeneratedCode(generateLedgerScript(cfg));
    expect(res.ok).toBe(true);
    if (res.ok) expect(res.config).toEqual(cfg);
  });

  it('config #5: genetic tuning round-trips all GA control fields + every wf_set field', () => {
    const cfg = buildLedgerConfig({
      workflowSetConfig: {
        ...useWorkflowStore.getState().workflowSetConfig,
        tuningMethod: 'genetic',
        geneticPopulationSize: 80,
        geneticCrossoverRate: 0.7,
        geneticMutationRate: 0.2,
        geneticEliteCount: 4,
        geneticSelection: 'roulette',
        geneticCrossover: 'blend',
        useRawEvaluator: true,
        parallelWorkers: -2,
        suppressWarnings: true,
        showProgress: true,
        flattenFolds: true,
        prePrepRecipes: true,
        perGroupPrep: false,
        enforceMaxGridSize: false,
        verbose: false,
        simAnnealRestart: false,
      } as WorkflowSetConfig,
    });
    const res = parseGeneratedCode(generateLedgerScript(cfg));
    expect(res.ok).toBe(true);
    if (res.ok) expect(res.config).toEqual(cfg);
  });

  it('config #6: random tuning + group/nested fit + excluded groups + nan handling + drop_na strategy', () => {
    const cfg = buildLedgerConfig({
      recipes: [RECIPE_A],
      models: [MODEL_LINEAR, MODEL_XGB_TUNED],
      workflowSetConfig: {
        ...useWorkflowStore.getState().workflowSetConfig,
        tuningMethod: 'random',
        fitMode: 'nested',
        mode: 'individual',
        cvFolds: 3,
      } as WorkflowSetConfig,
      dataConfig: {
        dateColumn: 'date',
        outcomeColumn: 'sales',
        groupColumn: 'store',
        excludedGroups: ['store_A', 'store_B'],
        trainTestSplit: 0.75,
        splitType: 'time',
        nanHandling: { enabled: true, strategy: 'truncate_and_drop' },
      },
    });
    const res = parseGeneratedCode(generateLedgerScript(cfg));
    expect(res.ok).toBe(true);
    if (res.ok) expect(res.config).toEqual(cfg);
  });

  it('config #7: race_anova + random-split data + string param with comma + sim_anneal fields', () => {
    const cfg = buildLedgerConfig({
      recipes: [
        {
          id: 'r1',
          name: 'Tricky',
          formula: 'y ~ a + b',
          steps: [
            {
              id: 's1',
              type: 'step_mutate',
              name: 'Mutate',
              category: 'derive',
              columns: 'all_predictors',
              params: { expr: 'log(x), sqrt(y)', flag: true, n: 0 },
              enabled: true,
            },
          ],
        },
      ],
      workflowSetConfig: {
        ...useWorkflowStore.getState().workflowSetConfig,
        tuningMethod: 'race_anova',
        raceBurnIn: 6,
        raceConfidence: 0.01,
        raceMinMargin: 0.02,
        simAnnealCooling: 0.85,
      } as WorkflowSetConfig,
      dataConfig: {
        dateColumn: null,
        outcomeColumn: 'y',
        groupColumn: null,
        excludedGroups: [],
        trainTestSplit: 0.8,
        splitType: 'random',
        nanHandling: { enabled: false, strategy: 'none' },
      },
    });
    const res = parseGeneratedCode(generateLedgerScript(cfg));
    expect(res.ok).toBe(true);
    if (res.ok) expect(res.config).toEqual(cfg);
  });

  it('serialize accepts the full store shape (not just LedgerConfig)', () => {
    const text = generateLedgerScript(useWorkflowStore.getState());
    const res = parseGeneratedCode(text);
    expect(res.ok).toBe(true);
    if (res.ok) expect(res.config).toEqual(pickLedgerConfig(useWorkflowStore.getState()));
  });

  it('emitted ledger carries the version line + both fences', () => {
    const text = generateLedgerScript(buildLedgerConfig());
    expect(text.split('\n')[0].trim()).toBe(PY_LEDGER_FENCE_OPEN);
    expect(text.trimEnd().split('\n').pop()!.trim()).toBe(PY_LEDGER_FENCE_CLOSE);
    expect(text).toContain(VERSION_LINE);
  });

  it('round-trip survives surrounding human commentary / script outside the fence', () => {
    const block = generateLedgerScript(buildLedgerConfig({ recipes: [RECIPE_A] }));
    const decorated = `import pandas as pd\n\ndf = pd.read_csv("x.csv")\n\n${block}\n\n# more notes below\nprint("done")`;
    const res = parseGeneratedCode(decorated);
    expect(res.ok).toBe(true);
    if (res.ok) expect(res.config.recipes).toEqual([RECIPE_A]);
  });
});

// ============================================
// 2. Reject, never partial-apply (never eval)
// ============================================

describe('reject malformed / unknown / out-of-range / truncated Python', () => {
  it('missing opening fence -> {ok:false}', () => {
    const res = parseGeneratedCode('data = configure_data()\n');
    expect(res.ok).toBe(false);
    if (!res.ok) expect(res.error).toMatch(/opening fence/i);
  });

  it('truncated: opening fence but no closing fence -> {ok:false}', () => {
    const block = generateLedgerScript(buildLedgerConfig());
    const truncated = block.split('\n').slice(0, -1).join('\n'); // drop close fence
    const res = parseGeneratedCode(truncated);
    expect(res.ok).toBe(false);
    if (!res.ok) expect(res.error).toMatch(/closing fence/i);
  });

  it('missing version line inside fence -> {ok:false}', () => {
    const res = parseGeneratedCode(
      `${PY_LEDGER_FENCE_OPEN}\ndata = configure_data()\n${PY_LEDGER_FENCE_CLOSE}`
    );
    expect(res.ok).toBe(false);
    if (!res.ok) expect(res.error).toMatch(/version/i);
  });

  it('wrong version line inside fence -> {ok:false} with line', () => {
    const res = parseGeneratedCode(
      `${PY_LEDGER_FENCE_OPEN}\n# ledger-version: 999\n${PY_LEDGER_FENCE_CLOSE}`
    );
    expect(res.ok).toBe(false);
    if (!res.ok) {
      expect(res.error).toMatch(/version/i);
      expect(res.line).toBeGreaterThan(0);
    }
  });

  it('unknown column selector on a step -> {ok:false} with line', () => {
    const block = generateLedgerScript(buildLedgerConfig({ recipes: [RECIPE_A] }));
    const corrupted = block.replace('all_numeric_predictors()', 'all_the_things()');
    const res = parseGeneratedCode(corrupted);
    expect(res.ok).toBe(false);
    if (!res.ok) {
      expect(res.error).toMatch(/selector|columns/i);
      expect(res.line).toBeGreaterThan(0);
    }
  });

  it('out-of-range cvFolds (negative) -> {ok:false}', () => {
    const block = generateLedgerScript(buildLedgerConfig());
    const corrupted = block.replace(/wf_set\.set\(cvFolds=\d+\)/, 'wf_set.set(cvFolds=-5)');
    const res = parseGeneratedCode(corrupted);
    expect(res.ok).toBe(false);
    if (!res.ok) expect(res.error).toMatch(/cvFolds/i);
  });

  it('out-of-range conformal alpha (>=1) -> {ok:false}', () => {
    const block = generateLedgerScript(buildLedgerConfig());
    const corrupted = block.replace(/alpha=[\d.]+/, 'alpha=1.5');
    const res = parseGeneratedCode(corrupted);
    expect(res.ok).toBe(false);
    if (!res.ok) expect(res.error).toMatch(/alpha/i);
  });

  it('unknown tuning method -> {ok:false}', () => {
    const block = generateLedgerScript(buildLedgerConfig());
    const corrupted = block.replace(/tune\(method="none"\)/, 'tune(method="quantum")');
    const res = parseGeneratedCode(corrupted);
    expect(res.ok).toBe(false);
    if (!res.ok) expect(res.error).toMatch(/method/i);
  });

  it('non-finite number (NaN literal) -> {ok:false}', () => {
    const block = generateLedgerScript(buildLedgerConfig());
    const corrupted = block.replace(/wf_set\.set\(cvFolds=\d+\)/, 'wf_set.set(cvFolds=nan)');
    const res = parseGeneratedCode(corrupted);
    expect(res.ok).toBe(false);
  });

  it('unrecognized statement inside the fence -> {ok:false} with line', () => {
    const block = generateLedgerScript(buildLedgerConfig());
    const corrupted = block.replace(
      VERSION_LINE,
      `${VERSION_LINE}\nos.system("rm -rf /")`
    );
    const res = parseGeneratedCode(corrupted);
    expect(res.ok).toBe(false);
    if (!res.ok) {
      expect(res.error).toMatch(/unrecognized/i);
      expect(res.line).toBeGreaterThan(0);
    }
  });

  it('missing a required wf_set field (truncated set chain) -> {ok:false}', () => {
    const block = generateLedgerScript(buildLedgerConfig());
    const corrupted = block
      .split('\n')
      .filter((l) => !l.includes('wf_set.set(maxModelFits='))
      .join('\n');
    const res = parseGeneratedCode(corrupted);
    expect(res.ok).toBe(false);
    if (!res.ok) expect(res.error).toMatch(/maxModelFits/i);
  });

  it('missing the data block entirely -> {ok:false}', () => {
    const block = generateLedgerScript(buildLedgerConfig());
    const corrupted = block
      .split('\n')
      .filter((l) => !l.startsWith('data = configure_data'))
      .join('\n');
    const res = parseGeneratedCode(corrupted);
    expect(res.ok).toBe(false);
    if (!res.ok) expect(res.error).toMatch(/data/i);
  });

  it('a positional (non-keyword) argument in a kwarg-only call -> {ok:false}', () => {
    const block = generateLedgerScript(buildLedgerConfig());
    const corrupted = block.replace('tune(method="none")', 'tune("none")');
    const res = parseGeneratedCode(corrupted);
    expect(res.ok).toBe(false);
  });

  it('eval-looking body is treated as unrecognized statements, NEVER executed', () => {
    (globalThis as Record<string, unknown>).__PY_LEDGER_PWNED__ = false;
    const malicious = `${PY_LEDGER_FENCE_OPEN}\n${VERSION_LINE}\n(globalThis.__PY_LEDGER_PWNED__ = true)\n__import__("os").system("touch /tmp/pwned")\n${PY_LEDGER_FENCE_CLOSE}`;
    const res = parseGeneratedCode(malicious);
    expect(res.ok).toBe(false);
    // Tripwire: the assignment expression must NOT have run.
    expect((globalThis as Record<string, unknown>).__PY_LEDGER_PWNED__).toBe(false);
  });

  it('string param crafted to look like a call is parsed as a STRING, not executed', () => {
    (globalThis as Record<string, unknown>).__PY_LEDGER_PWNED2__ = false;
    // The param VALUE is a string literal that happens to contain code-looking
    // text. parsePyValue must keep it a string; nothing runs.
    const cfg = buildLedgerConfig({
      recipes: [
        {
          id: 'r1',
          name: 'x',
          formula: 'y ~ .',
          steps: [
            {
              id: 's1',
              type: 'step_mutate',
              name: 'M',
              category: 'derive',
              columns: 'all_predictors',
              params: { code: 'globalThis.__PY_LEDGER_PWNED2__ = true' },
              enabled: true,
            },
          ],
        },
      ],
    });
    const res = parseGeneratedCode(generateLedgerScript(cfg));
    expect(res.ok).toBe(true);
    if (res.ok) {
      expect(res.config.recipes[0].steps[0].params.code).toBe(
        'globalThis.__PY_LEDGER_PWNED2__ = true'
      );
    }
    expect((globalThis as Record<string, unknown>).__PY_LEDGER_PWNED2__).toBe(false);
  });
});

// ============================================
// 3. Applying through the EXISTING setters — reject => no mutation
// ============================================

/**
 * Mirror of LiveCodePreview's Python Apply: parse via parseGeneratedCode, and
 * ONLY on {ok:true} write through the existing store setters. On {ok:false} it
 * must be a no-op. This is the exact contract the component upholds.
 */
function applyPythonLedger(text: string): { ok: boolean } {
  const res = parseGeneratedCode(text);
  if (!res.ok) return { ok: false };
  const store = useWorkflowStore.getState();
  const c = res.config;
  store.setRecipes(c.recipes);
  store.setModels(c.models);
  store.setWorkflowSetConfig(c.workflowSetConfig);
  store.setConformalConfig(c.conformalConfig);
  store.setTimeSeriesSplitConfig(c.timeSeriesSplitConfig);
  store.setDataConfig({
    ...c.dataConfig,
    nanHandling: {
      ...store.dataConfig.nanHandling,
      enabled: c.dataConfig.nanHandling.enabled,
      strategy: c.dataConfig.nanHandling.strategy,
    },
  });
  return { ok: true };
}

describe('store integration through existing setters (no second write path)', () => {
  it('applying a VALID Python ledger writes through setters and re-serializes identically', () => {
    const target = buildLedgerConfig({
      recipes: [RECIPE_A, RECIPE_B],
      models: [MODEL_LINEAR, MODEL_XGB_TUNED],
      workflowSetConfig: {
        ...useWorkflowStore.getState().workflowSetConfig,
        tuningMethod: 'random',
        cvFolds: 3,
      } as WorkflowSetConfig,
    });
    const block = generateLedgerScript(target);

    const result = applyPythonLedger(block);
    expect(result.ok).toBe(true);

    const after = pickLedgerConfig(useWorkflowStore.getState());
    expect(after.recipes).toEqual(target.recipes);
    expect(after.models).toEqual(target.models);
    expect(after.workflowSetConfig.tuningMethod).toBe('random');
    expect(after.workflowSetConfig.cvFolds).toBe(3);

    const reRes = parseGeneratedCode(generateLedgerScript(useWorkflowStore.getState()));
    expect(reRes.ok).toBe(true);
    if (reRes.ok) expect(reRes.config).toEqual(target);
  });

  it('applying a MALFORMED Python ledger does NOT mutate the store (byte-identical)', () => {
    useWorkflowStore.getState().setRecipes([RECIPE_A]);
    useWorkflowStore.getState().setModels([MODEL_XGB_TUNED]);
    const before = pickLedgerConfig(useWorkflowStore.getState());

    const malformed = `${PY_LEDGER_FENCE_OPEN}\n${VERSION_LINE}\nthis is not python\n${PY_LEDGER_FENCE_CLOSE}`;
    const result = applyPythonLedger(malformed);
    expect(result.ok).toBe(false);

    const after = pickLedgerConfig(useWorkflowStore.getState());
    expect(after).toEqual(before);
  });

  it('applying a ledger with an unknown step selector does NOT mutate the store', () => {
    useWorkflowStore.getState().setModels([MODEL_LINEAR]);
    const before = pickLedgerConfig(useWorkflowStore.getState());

    const cfg = buildLedgerConfig({ recipes: [RECIPE_A] });
    const corrupted = generateLedgerScript(cfg).replace(
      'all_numeric_predictors()',
      'bogus_selector()'
    );
    const result = applyPythonLedger(corrupted);
    expect(result.ok).toBe(false);

    const after = pickLedgerConfig(useWorkflowStore.getState());
    expect(after).toEqual(before);
  });

  it('applying preserves nanHandling STATS while updating enabled/strategy', () => {
    useWorkflowStore.getState().setDataConfig({
      nanHandling: {
        enabled: false,
        strategy: 'none',
        targetNanCount: 42,
        targetNanPercent: 3.5,
        trailingNanCount: 7,
        scatteredNanCount: 2,
        maxActualDate: '2023-06-01',
        affectedGroups: [{ group: 'A', nanCount: 5, maxDate: '2023-05-01' }],
      },
    });

    const cfg = buildLedgerConfig();
    const block = generateLedgerScript({
      ...cfg,
      dataConfig: {
        ...cfg.dataConfig,
        nanHandling: { enabled: true, strategy: 'drop_na' },
      },
    });
    const result = applyPythonLedger(block);
    expect(result.ok).toBe(true);

    const nh = useWorkflowStore.getState().dataConfig.nanHandling;
    expect(nh.enabled).toBe(true);
    expect(nh.strategy).toBe('drop_na');
    expect(nh.targetNanCount).toBe(42);
    expect(nh.trailingNanCount).toBe(7);
    expect(nh.affectedGroups).toEqual([{ group: 'A', nanCount: 5, maxDate: '2023-05-01' }]);
  });

  it('applying a ledger with no fence does NOT mutate the store', () => {
    const before = pickLedgerConfig(useWorkflowStore.getState());
    const result = applyPythonLedger('just some python\nrecipe = Recipe("y ~ .")\n');
    expect(result.ok).toBe(false);
    const after = pickLedgerConfig(useWorkflowStore.getState());
    expect(after).toEqual(before);
  });
});
