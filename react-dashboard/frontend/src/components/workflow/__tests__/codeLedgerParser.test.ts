/**
 * P2-7 two-way Code Ledger — parser/serializer acceptance (CT-1 / R6).
 *
 * The two-way path is gated behind THIS suite. It pins the three guarantees the
 * design spec (FINAL_design_spec.md R6 / B Risk #1) requires:
 *
 *   1. ROUND-TRIP: parseConfigBlock(serializeConfig(x)).config deep-equals x,
 *      across several configs (multi-recipe, multi-model, tuning on/off).
 *   2. REJECT, never partial-apply: malformed block (bad JSON, unknown step,
 *      missing fence, out-of-range) -> {ok:false}; applying it must NOT mutate
 *      the store. (Store integration is exercised through the same setters
 *      LiveCodePreview uses — no second write path.)
 *   3. NEVER eval: a block whose body is a malicious expression is rejected as
 *      malformed JSON, never executed.
 */
import { describe, it, expect, beforeEach } from 'vitest';
import {
  serializeConfig,
  parseConfigBlock,
  pickLedgerConfig,
  CONFIG_FENCE_OPEN,
  CONFIG_FENCE_CLOSE,
  LEDGER_CONFIG_VERSION,
  type LedgerConfig,
} from '../codeLedgerParser';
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
  ],
  enabled: true,
};

beforeEach(() => {
  useWorkflowStore.getState().resetWorkflow();
});

// ============================================
// 1. Round-trip
// ============================================

describe('round-trip: parse(serialize(x)) deep-equals x', () => {
  it('default store config', () => {
    const cfg = buildLedgerConfig();
    const res = parseConfigBlock(serializeConfig(cfg));
    expect(res.ok).toBe(true);
    if (res.ok) expect(res.config).toEqual(cfg);
  });

  it('multi-recipe, multi-model, tuning OFF', () => {
    const cfg = buildLedgerConfig({
      recipes: [RECIPE_A, RECIPE_B],
      models: [MODEL_LINEAR],
      workflowSetConfig: {
        ...useWorkflowStore.getState().workflowSetConfig,
        tuningMethod: 'none',
      } as WorkflowSetConfig,
    });
    const res = parseConfigBlock(serializeConfig(cfg));
    expect(res.ok).toBe(true);
    if (res.ok) expect(res.config).toEqual(cfg);
  });

  it('multi-model with tuning ON (grid) + tuned params with ranges/scales', () => {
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
    const res = parseConfigBlock(serializeConfig(cfg));
    expect(res.ok).toBe(true);
    if (res.ok) expect(res.config).toEqual(cfg);
  });

  it('bayes tuning + conformal enabled + explicit-date TS split', () => {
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
      } as TimeSeriesSplitConfig,
    });
    const res = parseConfigBlock(serializeConfig(cfg));
    expect(res.ok).toBe(true);
    if (res.ok) expect(res.config).toEqual(cfg);
  });

  it('genetic tuning config round-trips all GA control fields', () => {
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
      } as WorkflowSetConfig,
    });
    const res = parseConfigBlock(serializeConfig(cfg));
    expect(res.ok).toBe(true);
    if (res.ok) expect(res.config).toEqual(cfg);
  });

  it('serialized block carries the version + fences', () => {
    const text = serializeConfig(buildLedgerConfig());
    expect(text.startsWith(CONFIG_FENCE_OPEN)).toBe(true);
    expect(text.trimEnd().endsWith(CONFIG_FENCE_CLOSE)).toBe(true);
    expect(text).toContain(`"version": ${LEDGER_CONFIG_VERSION}`);
  });

  it('serialize accepts the full store shape (not just LedgerConfig)', () => {
    // pickLedgerConfig path: feed the raw store (with columnRoles etc.).
    const text = serializeConfig(useWorkflowStore.getState());
    const res = parseConfigBlock(text);
    expect(res.ok).toBe(true);
    if (res.ok) expect(res.config).toEqual(pickLedgerConfig(useWorkflowStore.getState()));
  });

  it('round-trip survives surrounding human commentary outside the fence', () => {
    const block = serializeConfig(buildLedgerConfig({ recipes: [RECIPE_A] }));
    const decorated = `# generated script above\nimport pandas as pd\n\n${block}\n\n# more notes below`;
    const res = parseConfigBlock(decorated);
    expect(res.ok).toBe(true);
    if (res.ok) expect(res.config.recipes).toEqual([RECIPE_A]);
  });
});

// ============================================
// 2. Reject, never partial-apply
// ============================================

describe('reject malformed input (never partial-apply, never eval)', () => {
  it('missing opening fence -> {ok:false}', () => {
    const res = parseConfigBlock('{"version":1,"config":{}}');
    expect(res.ok).toBe(false);
    if (!res.ok) expect(res.error).toMatch(/opening fence/i);
  });

  it('missing closing fence -> {ok:false}', () => {
    const res = parseConfigBlock(`${CONFIG_FENCE_OPEN}\n{"version":1}`);
    expect(res.ok).toBe(false);
    if (!res.ok) expect(res.error).toMatch(/closing fence/i);
  });

  it('empty block -> {ok:false}', () => {
    const res = parseConfigBlock(`${CONFIG_FENCE_OPEN}\n\n${CONFIG_FENCE_CLOSE}`);
    expect(res.ok).toBe(false);
    if (!res.ok) expect(res.error).toMatch(/empty/i);
  });

  it('malformed JSON -> {ok:false} with a line number', () => {
    const bad = `${CONFIG_FENCE_OPEN}\n{ "version": 1, "config": { , }\n${CONFIG_FENCE_CLOSE}`;
    const res = parseConfigBlock(bad);
    expect(res.ok).toBe(false);
    if (!res.ok) {
      expect(res.error).toMatch(/malformed json/i);
      // line is best-effort; when present it must be a positive integer.
      if (res.line !== undefined) expect(res.line).toBeGreaterThan(0);
    }
  });

  it('wrong version -> {ok:false}', () => {
    const body = JSON.stringify({ version: 999, config: {} });
    const res = parseConfigBlock(`${CONFIG_FENCE_OPEN}\n${body}\n${CONFIG_FENCE_CLOSE}`);
    expect(res.ok).toBe(false);
    if (!res.ok) expect(res.error).toMatch(/version/i);
  });

  it('unknown column selector on a step -> {ok:false}', () => {
    const cfg = buildLedgerConfig({ recipes: [RECIPE_A] });
    const block = serializeConfig(cfg);
    // Corrupt the selector to an unknown one.
    const corrupted = block.replace('"all_numeric"', '"all_the_things"');
    const res = parseConfigBlock(corrupted);
    expect(res.ok).toBe(false);
    if (!res.ok) expect(res.error).toMatch(/selector/i);
  });

  it('step missing required "type" -> {ok:false}', () => {
    const bad = {
      version: LEDGER_CONFIG_VERSION,
      config: {
        ...pickLedgerConfig(useWorkflowStore.getState()),
        recipes: [
          {
            id: 'r1',
            name: 'x',
            formula: 'y ~ .',
            steps: [{ id: 's1', name: 'n', category: 'c', columns: 'all_numeric', params: {}, enabled: true }],
          },
        ],
      },
    };
    const res = parseConfigBlock(
      `${CONFIG_FENCE_OPEN}\n${JSON.stringify(bad)}\n${CONFIG_FENCE_CLOSE}`
    );
    expect(res.ok).toBe(false);
    if (!res.ok) expect(res.error).toMatch(/type/i);
  });

  it('out-of-range tuningGridSize -> {ok:false}', () => {
    const cfg = buildLedgerConfig();
    const block = serializeConfig({
      ...cfg,
      workflowSetConfig: { ...cfg.workflowSetConfig, tuningGridSize: -5 },
    });
    const res = parseConfigBlock(block);
    expect(res.ok).toBe(false);
    if (!res.ok) expect(res.error).toMatch(/tuningGridSize/i);
  });

  it('conformal alpha out of (0,1) -> {ok:false}', () => {
    const cfg = buildLedgerConfig();
    const block = serializeConfig({
      ...cfg,
      conformalConfig: { ...cfg.conformalConfig, alpha: 1.5 },
    });
    const res = parseConfigBlock(block);
    expect(res.ok).toBe(false);
    if (!res.ok) expect(res.error).toMatch(/alpha/i);
  });

  it('NaN-injected numeric (via JSON null) -> {ok:false}', () => {
    const cfg = buildLedgerConfig();
    // JSON cannot encode NaN; a hand-editor might write null. Reject it.
    const block = serializeConfig(cfg).replace(
      /"cvFolds":\s*\d+/,
      '"cvFolds": null'
    );
    const res = parseConfigBlock(block);
    expect(res.ok).toBe(false);
    if (!res.ok) expect(res.error).toMatch(/cvFolds/i);
  });

  it('an eval-looking body is treated as malformed JSON, NEVER executed', () => {
    // If this were eval'd it would throw a ReferenceError synchronously; instead
    // parseConfigBlock must return {ok:false} cleanly. We also set a tripwire.
    (globalThis as Record<string, unknown>).__LEDGER_PWNED__ = false;
    const malicious = `${CONFIG_FENCE_OPEN}\n(globalThis.__LEDGER_PWNED__ = true)\n${CONFIG_FENCE_CLOSE}`;
    const res = parseConfigBlock(malicious);
    expect(res.ok).toBe(false);
    expect((globalThis as Record<string, unknown>).__LEDGER_PWNED__).toBe(false);
  });
});

// ============================================
// 3. Applying a rejected block does NOT mutate the store
//    (uses the SAME setters LiveCodePreview's Apply uses — no second path)
// ============================================

/**
 * Mirror of LiveCodePreview's Apply: parse, and ONLY on ok write through the
 * existing store setters. On {ok:false} it must be a no-op. This is the exact
 * contract the component upholds; testing it here pins "reject => no mutation".
 */
function applyConfigBlock(text: string): { ok: boolean } {
  const res = parseConfigBlock(text);
  if (!res.ok) return { ok: false };
  const store = useWorkflowStore.getState();
  const c = res.config;
  store.setRecipes(c.recipes);
  store.setModels(c.models);
  store.setWorkflowSetConfig(c.workflowSetConfig);
  store.setConformalConfig(c.conformalConfig);
  store.setTimeSeriesSplitConfig(c.timeSeriesSplitConfig);
  // Mirror the component: shallow-merge dataConfig but preserve nanHandling
  // STATS (the ledger only carries enabled/strategy).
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

describe('store integration through existing setters', () => {
  it('applying a VALID block writes through setters and re-serializes identically', () => {
    const target = buildLedgerConfig({
      recipes: [RECIPE_A, RECIPE_B],
      models: [MODEL_LINEAR, MODEL_XGB_TUNED],
      workflowSetConfig: {
        ...useWorkflowStore.getState().workflowSetConfig,
        tuningMethod: 'random',
        cvFolds: 3,
      } as WorkflowSetConfig,
    });
    const block = serializeConfig(target);

    const result = applyConfigBlock(block);
    expect(result.ok).toBe(true);

    // The store now holds the applied config.
    const after = pickLedgerConfig(useWorkflowStore.getState());
    expect(after.recipes).toEqual(target.recipes);
    expect(after.models).toEqual(target.models);
    expect(after.workflowSetConfig.tuningMethod).toBe('random');
    expect(after.workflowSetConfig.cvFolds).toBe(3);

    // And re-serializing the store reproduces the same config block.
    const reRes = parseConfigBlock(serializeConfig(useWorkflowStore.getState()));
    expect(reRes.ok).toBe(true);
    if (reRes.ok) expect(reRes.config).toEqual(target);
  });

  it('applying a MALFORMED block does NOT mutate the store (byte-identical)', () => {
    // Seed a known config first.
    useWorkflowStore.getState().setRecipes([RECIPE_A]);
    useWorkflowStore.getState().setModels([MODEL_XGB_TUNED]);
    const before = pickLedgerConfig(useWorkflowStore.getState());

    const malformed = `${CONFIG_FENCE_OPEN}\n{ not valid json }\n${CONFIG_FENCE_CLOSE}`;
    const result = applyConfigBlock(malformed);
    expect(result.ok).toBe(false);

    const after = pickLedgerConfig(useWorkflowStore.getState());
    expect(after).toEqual(before);
  });

  it('applying a block with an unknown step does NOT mutate the store', () => {
    useWorkflowStore.getState().setModels([MODEL_LINEAR]);
    const before = pickLedgerConfig(useWorkflowStore.getState());

    const cfg = buildLedgerConfig({ recipes: [RECIPE_A] });
    const corrupted = serializeConfig(cfg).replace('"all_numeric"', '"bogus_selector"');
    const result = applyConfigBlock(corrupted);
    expect(result.ok).toBe(false);

    const after = pickLedgerConfig(useWorkflowStore.getState());
    expect(after).toEqual(before);
  });

  it('applying preserves nanHandling STATS while updating enabled/strategy', () => {
    // Seed data-derived NaN stats that the ledger never serializes.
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

    // Edit the config block to enable NaN handling with a strategy.
    const cfg = buildLedgerConfig();
    const block = serializeConfig({
      ...cfg,
      dataConfig: {
        ...cfg.dataConfig,
        nanHandling: { enabled: true, strategy: 'drop_na' },
      },
    });
    const result = applyConfigBlock(block);
    expect(result.ok).toBe(true);

    const nh = useWorkflowStore.getState().dataConfig.nanHandling;
    // Editable fields updated...
    expect(nh.enabled).toBe(true);
    expect(nh.strategy).toBe('drop_na');
    // ...stats preserved (not clobbered to defaults).
    expect(nh.targetNanCount).toBe(42);
    expect(nh.trailingNanCount).toBe(7);
    expect(nh.affectedGroups).toEqual([{ group: 'A', nanCount: 5, maxDate: '2023-05-01' }]);
  });

  it('applying a block with no fence does NOT mutate the store', () => {
    const before = pickLedgerConfig(useWorkflowStore.getState());
    const result = applyConfigBlock('just some python\nrecipe = Recipe("y ~ .")\n');
    expect(result.ok).toBe(false);
    const after = pickLedgerConfig(useWorkflowStore.getState());
    expect(after).toEqual(before);
  });
});
