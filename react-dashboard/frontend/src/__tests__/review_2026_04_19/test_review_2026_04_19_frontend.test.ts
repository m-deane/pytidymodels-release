/**
 * Dashboard review 2026-04-19 — frontend regression tests.
 *
 * Three append-only blocks (D1/D2/D3). Do not touch other clusters' regions.
 * Cluster agents append inside their own marker block only.
 */
import { describe, it, expect } from 'vitest';

// ─────────────────────────────────────────────────────────
// Cluster D1 — Correctness
// ─────────────────────────────────────────────────────────
import { ALL_MODELS } from '../../data/modelDefinitions';
import {
  evaluateGroupR2Regime,
  classifyVif,
} from '../../utils/metricThresholds';

describe('Cluster D1 — Correctness', () => {
  it('H-S2: sarimax_reg is marked deprecated and points to arima_reg', () => {
    const entry = ALL_MODELS.find((m) => m.type === 'sarimax_reg');
    expect(entry).toBeDefined();
    expect(entry!.deprecated).toBe(true);
    expect(entry!.replacedBy).toBe('arima_reg');
  });

  it('H4: banner triggers at > 50% negative test R²', () => {
    const result = evaluateGroupR2Regime([
      { group: 'A', testR2: -1 },
      { group: 'B', testR2: -2 },
      { group: 'C', testR2: 0.1 },
    ]);
    expect(result.severity).toBe('critical');
  });

  it('H4: banner is absent when every group has positive test R²', () => {
    const result = evaluateGroupR2Regime([
      { group: 'A', testR2: 0.4 },
      { group: 'B', testR2: 0.7 },
    ]);
    expect(result.severity).toBe('ok');
  });

  it('H5: classifyVif buckets are ok/warn/critical', () => {
    expect(classifyVif(1)).toBe('ok');
    expect(classifyVif(12)).toBe('warn');
    expect(classifyVif(31)).toBe('critical');
  });
});

// H2/M6: Saved Datasets filter helper
import { filterDatasets } from '../../features/workflow/savedDatasetsHelpers';

describe('H2/M6: filterDatasets', () => {
  const items = [
    { file_id: 'a', name: 'refinery_margins.csv' },
    { file_id: 'b', name: 'test_data_xyz.csv' },
    { file_id: 'c', name: 'boston_housing.csv' },
  ];

  it('narrows the list by filename substring', () => {
    expect(filterDatasets(items, 'refin')).toHaveLength(1);
    expect(filterDatasets(items, 'test_data_')).toHaveLength(1);
  });

  it('returns the whole list for an empty query', () => {
    expect(filterDatasets(items, '')).toHaveLength(3);
    expect(filterDatasets(items, '   ')).toHaveLength(3);
  });

  it('is case-insensitive', () => {
    expect(filterDatasets(items, 'BOSTON')).toHaveLength(1);
  });

  it('matches on file_id too so tooltips stay in sync', () => {
    const hits = filterDatasets(items, 'b');
    expect(hits.map(d => d.file_id).sort()).toEqual(['b', 'c']);
  });
});

// M1: drill-down bar rotates its x-axis when >6 groups
import { computeDrillDownLayout } from '../../components/charts/drillDownLayout';

describe('M1: computeDrillDownLayout', () => {
  const baseOpts = {
    currentGroupCol: 'region',
    aggLabel: 'Sum of sales',
    colors: { paper: '#000', bg: '#111', text: '#fff', grid: '#333' },
    height: 320,
  };

  it('keeps x-axis horizontal for 6 or fewer groups', () => {
    const layout = computeDrillDownLayout(
      ['A', 'B', 'C', 'D', 'E', 'F'],
      baseOpts,
    );
    const xaxis = layout.xaxis as { tickangle: number };
    expect(xaxis.tickangle).toBe(0);
  });

  it('rotates x-axis labels to -45° for 7+ groups', () => {
    const layout = computeDrillDownLayout(
      ['A', 'B', 'C', 'D', 'E', 'F', 'G'],
      baseOpts,
    );
    const xaxis = layout.xaxis as { tickangle: number };
    expect(xaxis.tickangle).toBeLessThanOrEqual(-30);
  });
});

// ─────────────────────────────────────────────────────────
// Cluster D2 — Security & production readiness
// ─────────────────────────────────────────────────────────
import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';

/** Resolve a path relative to the react-dashboard root. */
function repoPath(...parts: string[]): string {
  // __dirname at runtime is .../frontend/src/__tests__/review_2026_04_19
  return resolve(__dirname, '..', '..', '..', '..', ...parts);
}

describe('Cluster D2 — Security', () => {
  it('M-S4: DataUploadSection surfaces the 100 MB upload cap', () => {
    const panel = readFileSync(
      repoPath('frontend', 'src', 'features', 'workflow', 'DataUploadSection.tsx'),
      'utf-8',
    );
    expect(panel).toContain('Maximum file size');
    expect(panel).toContain('100 MB');
  });

  it('Enh 12: .env.production.example enumerates every config var', () => {
    const env = readFileSync(
      repoPath('.env.production.example'),
      'utf-8',
    );
    for (const key of [
      'CORS_ORIGINS',
      'CORS_METHODS',
      'CORS_HEADERS',
      'DEBUG',
      'MAX_UPLOAD_SIZE',
      'RATE_LIMIT_GENERAL',
      'RATE_LIMIT_EXECUTE',
      'API_PREFIX',
    ]) {
      expect(env).toContain(key);
    }
  });

  it('L-S1: the dashboard README documents the /api prefix', () => {
    const readme = readFileSync(repoPath('README.md'), 'utf-8');
    expect(readme).toContain('## API Prefix');
    expect(readme).toContain('/api');
    expect(readme).toContain('/api/v1');
  });
});

// ─────────────────────────────────────────────────────────
// Cluster D3 — Enhancements & polish
// ─────────────────────────────────────────────────────────
import { generateTuning } from '../../utils/codeGenerator';
import type { WorkflowSetConfig, ModelConfig, ModelParam, RecipeConfig } from '../../store/workflowStore';

function makeBaseWfConfig(
  overrides: Partial<WorkflowSetConfig> = {},
): WorkflowSetConfig {
  const base: WorkflowSetConfig = {
    name: 'test',
    mode: 'individual',
    fitMode: 'standard',
    cvFolds: 3,
    tuningMethod: 'genetic',
    tuningGridSize: 10,
    tuningMaxIterations: 20,
    maxModelFits: 500,
    maxGridSize: 50,
    metrics: ['rmse'],
    primaryMetric: 'rmse',
    parallelWorkers: 1,
    randomSeed: 42,
    perGroupPrep: false,
    prePrepRecipes: false,
    raceBurnIn: 4,
    raceConfidence: 0.05,
    raceMinMargin: 0.05,
    simAnnealRestart: true,
    simAnnealCooling: 0.9,
    geneticPopulationSize: 20,
    geneticCrossoverRate: 0.8,
    geneticMutationRate: 0.1,
    geneticEliteCount: 2,
    geneticSelection: 'tournament',
    geneticCrossover: 'uniform',
    enforceMaxGridSize: true,
    verbose: false,
    suppressWarnings: true,
    showProgress: false,
    minGroupSize: 30,
    flattenFolds: false,
    allowPooledFallback: false,
    // Enh 3: optional raw-evaluator opt-in.
    useRawEvaluator: false,
  };
  return { ...base, ...overrides };
}

const tunableModel: ModelConfig = {
  id: 'm1',
  name: 'rand_forest',
  type: 'rand_forest',
  engine: 'sklearn',
  mode: 'regression',
  enabled: true,
  params: [
    {
      name: 'mtry',
      value: 3,
      tune: true,
      tuneRange: [1, 10],
      tuneScale: 'linear',
      type: 'integer',
    } as ModelParam,
  ],
};
const noopRecipe: RecipeConfig = {
  id: 'r1',
  name: 'baseline',
  formula: 'y ~ x1 + x2 + x3',
  steps: [],
};

describe('Cluster D3 — Enhancements', () => {
  it('Enh 3: tune_genetic snippet omits use_raw_evaluator when toggle off', () => {
    const wf = makeBaseWfConfig({ useRawEvaluator: false });
    const section = generateTuning(wf, [tunableModel], [noopRecipe]);
    expect(section.code).toContain('tune_genetic(');
    expect(section.code).not.toContain('use_raw_evaluator=');
  });

  it('Enh 3: tune_genetic snippet emits use_raw_evaluator=True when toggle on', () => {
    const wf = makeBaseWfConfig({ useRawEvaluator: true });
    const section = generateTuning(wf, [tunableModel], [noopRecipe]);
    expect(section.code).toContain('tune_genetic(');
    expect(section.code).toContain('use_raw_evaluator=True');
  });

  it('Enh 3: use_raw_evaluator is only emitted for tune_genetic, not other tuners', () => {
    for (const method of ['grid', 'random', 'bayes', 'sim_anneal']) {
      const wf = makeBaseWfConfig({
        tuningMethod: method as WorkflowSetConfig['tuningMethod'],
        useRawEvaluator: true,
      });
      const section = generateTuning(wf, [tunableModel], [noopRecipe]);
      expect(section.code).not.toContain('use_raw_evaluator=');
    }
  });

  it('Enh 3: TuningConfigPanel guardrail banner guards pop_size * n_generations', () => {
    // Source-scan regression so the panel's guardrail text doesn't regress.
    const panel = readFileSync(
      repoPath('frontend', 'src', 'components', 'workflow', 'TuningConfigPanel.tsx'),
      'utf-8',
    );
    // Guardrail banner must mention the raw-evaluator toggle + a guidance threshold.
    // Accept either multiplication syntax (* in arithmetic, x in display copy).
    expect(panel).toMatch(/pop_?size\s*[*x]\s*n_?generations/i);
    expect(panel).toContain('use_raw_evaluator');
    // Banner copy must advise turning on the raw evaluator when the search is expensive.
    expect(panel).toMatch(/Raw Evaluator|raw evaluator/);
  });
});
