import { test, expect, type APIRequestContext, type Page } from '@playwright/test';
import { readFileSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';

const HERE = dirname(fileURLToPath(import.meta.url));

/**
 * Real-use audit of the dashboard on the bundled JODI panels
 * (`example-jodi_crude_production`, `example-jodi_refinery_production`:
 * 49 countries x up to 270 monthly rows, outcome `value` in KBD).
 *
 * The files carry no time-varying predictor: `category`, `subcategory` and
 * `unit` hold one value each, and `mean_production` / `pct_zero` are
 * per-country constants computed over the whole series. So the series is
 * univariate per country and an analyst models it with outcome lags or a
 * time-series model, one model per country.
 *
 * EDA reads the full crude example. Modelling uses a five-country subset
 * (Saudi Arabia, United States of America, Russian Federation, Norway, Brazil)
 * uploaded with save=false, so no sidecar is left behind. One nested
 * linear_reg run on all 49 countries measures scale, and one with
 * min_group_size 215 skips the countries the row-count split left with 214 training rows (P7).
 *
 * Runs (real backend, started together in beforeAll):
 *   nested5  linear_reg + rand_forest + boost_tree + arima_reg + exp_smoothing,
 *            recipe `value ~ .` + step_lag(value, 1,12) + step_naomit, 80/20 time split
 *   tuned5   the same recipe, tune_grid on rand_forest min_n, time_series_cv folds
 *   full49   nested linear_reg on the full example, same recipe
 *   skip49   nested linear_reg + arima_reg on the full example, min_group_size 215 (above every country's 214 training rows)
 *
 * Tests named "DEFECT ..." are marked test.fail(): each asserts the behaviour
 * the dashboard should have, so it fails today and passes once fixed.
 */

const DATASET = 'example-jodi_crude_production';
const REFINERY = 'example-jodi_refinery_production';
const SUBSET_COUNTRIES = ['Brazil', 'Norway', 'Russian Federation', 'Saudi Arabia', 'United States of America'];
const ROLES = { target: 'value', date: 'date', group: 'country', predictors: [] as string[] };

type ModelConfig = { name: string; model_type: string; engine: string; params: Record<string, unknown> };
const LINEAR: ModelConfig = { name: 'Linear Regression', model_type: 'linear_reg', engine: 'sklearn', params: {} };
const FOREST: ModelConfig = { name: 'Random Forest', model_type: 'rand_forest', engine: 'sklearn', params: { trees: 100 } };
const BOOST: ModelConfig = { name: 'XGBoost', model_type: 'boost_tree', engine: 'xgboost', params: { trees: 100 } };
const ARIMA: ModelConfig = { name: 'ARIMA', model_type: 'arima_reg', engine: 'auto_arima', params: {} };
const ETS: ModelConfig = { name: 'ETS', model_type: 'exp_smoothing', engine: 'statsmodels', params: {} };

const LAG_STEPS = [
  { type: 'step_lag', params: { lags: '1,12' }, columns: { columns: ['value'] } },
  { type: 'step_naomit', params: {}, columns: {} },
];

function runPayload(
  fileId: string,
  models: ModelConfig[],
  extra: Record<string, unknown> = {},
  workflowSet: Record<string, unknown> = {},
) {
  return {
    data_file_id: fileId,
    column_roles: ROLES,
    split_config: { type: 'initial_time_split', prop: 0.8 },
    recipes: [{ name: 'base', formula: 'value ~ .', steps: LAG_STEPS }],
    models,
    workflow_set: { mode: 'cross', fit_mode: 'nested', per_group_prep: true, ...workflowSet },
    tuning: { method: 'none' },
    cv: { type: 'vfold_cv', v: 2, enabled: false },
    metrics: { primary: 'rmse', all: ['rmse', 'mae', 'r_squared'] },
    execution: { n_jobs: 1, generate_shap: false, random_seed: 42 },
    ...extra,
  };
}

async function startJob(request: APIRequestContext, payload: unknown): Promise<string> {
  // /api/workflow/run is rate limited (10 a minute, shared by every client): wait and retry.
  let run = await request.post('/api/workflow/run', { data: payload });
  for (let attempt = 0; run.status() === 429 && attempt < 12; attempt += 1) {
    await new Promise((r) => setTimeout(r, 10_000));
    run = await request.post('/api/workflow/run', { data: payload });
  }
  expect(run.ok(), await run.text()).toBeTruthy();
  return (await run.json()).job_id as string;
}

async function waitJob(request: APIRequestContext, jobId: string, maxMs: number): Promise<string> {
  const end = Date.now() + maxMs;
  let status = 'pending';
  while (Date.now() < end) {
    const poll = await request.get(`/api/workflow/status/${jobId}`);
    status = (await poll.json()).status;
    if (['completed', 'completed_with_errors', 'failed', 'cancelled'].includes(status)) break;
    await new Promise((r) => setTimeout(r, 3000));
  }
  return status;
}

/** Upload the five-country subset as a session-only file (save=false: no sidecar). */
async function uploadSubset(request: APIRequestContext): Promise<string> {
  const csvPath = join(HERE, '..', '..', '..', 'backend', 'sample_data', 'jodi_crude_production.csv');
  const lines = readFileSync(csvPath, 'utf8').trim().split('\n');
  const header = lines[0];
  const idx = header.split(',').indexOf('country');
  const keep = lines.slice(1).filter((l) => SUBSET_COUNTRIES.includes(l.split(',')[idx]));
  const buffer = Buffer.from([header, ...keep].join('\n') + '\n');
  const res = await request.post('/api/data/upload?save=false', {
    multipart: { file: { name: 'jodi_crude_5.csv', mimeType: 'text/csv', buffer } },
  });
  expect(res.ok(), await res.text()).toBeTruthy();
  const body = await res.json();
  expect(body.rows).toBe(1332);
  return body.file_id as string;
}

async function dismissTour(page: Page) {
  const skip = page.getByRole('button', { name: /skip tour/i });
  if (await skip.isVisible({ timeout: 2_000 }).catch(() => false)) await skip.click();
}

/** Fresh storage with the onboarding wizard marked as seen. */
async function seedFresh(page: Page) {
  await page.addInitScript(() => {
    if (sessionStorage.getItem('__jodi_seeded')) return;
    sessionStorage.setItem('__jodi_seeded', '1');
    localStorage.clear();
    localStorage.setItem(
      'onboarding-storage',
      JSON.stringify({ state: { hasSeenWizard: true, showWizard: false }, version: 0 }),
    );
  });
}

/** Data tab -> Saved Datasets -> Load on the bundled example's own row (by file id). */
async function loadExample(page: Page, fileId = DATASET) {
  await seedFresh(page);
  await page.goto('/workflow/data');
  await dismissTour(page);
  const row = page.locator(`[data-testid="saved-dataset-row"][title="file_id: ${fileId}"]`);
  await row.scrollIntoViewIfNeeded();
  await row.getByRole('button', { name: /^Load/ }).click();
  await expect(page.getByText('Dataset loaded')).toBeVisible({ timeout: 30_000 });
  await expect
    .poll(() =>
      page.evaluate(() => JSON.parse(localStorage.getItem('workflow-storage') ?? '{}').state?.dataConfig?.outcomeColumn),
    )
    .toBe('value');
}

/** Open `urlPath` with `jobId` as the only run in history. */
async function openJob(page: Page, jobId: string, urlPath: string, models: string[]) {
  await page.addInitScript(
    ({ id, mods }) => {
      if (sessionStorage.getItem('__jodi_job')) return;
      sessionStorage.setItem('__jodi_job', '1');
      localStorage.setItem(
        'onboarding-storage',
        JSON.stringify({ state: { hasSeenWizard: true, showWizard: false }, version: 0 }),
      );
      localStorage.setItem(
        'workflow-storage',
        JSON.stringify({
          state: {
            workflowHistory: [
              {
                id,
                name: 'JODI crude',
                timestamp: new Date().toISOString(),
                status: 'completed',
                duration: 1,
                numWorkflows: mods.length,
                numModels: mods.length,
                recipes: ['base'],
                models: mods,
                tuningMethod: 'none',
              },
            ],
          },
          version: 0,
        }),
      );
      localStorage.removeItem('results-storage');
      localStorage.removeItem('report-tile-storage');
    },
    { id: jobId, mods: models },
  );
  await page.goto(urlPath);
  await dismissTour(page);
}

type Row = Record<string, unknown>;

async function resultOf(request: APIRequestContext, jobId: string): Promise<Record<string, unknown>> {
  const body = await (await request.get(`/api/results/${jobId}`)).json();
  return (body.results ?? body) as Record<string, unknown>;
}

function statRows(body: unknown): Row[] {
  if (Array.isArray(body)) return body;
  const obj = body as Record<string, unknown>;
  return (obj.stats ?? obj.data ?? []) as Row[];
}

/** POST /api/interpret/shap/compute, waiting while another computation holds the server (409). */
async function computeShap(request: APIRequestContext, jobId: string, modelId: string, group: string) {
  let res = await request.post('/api/interpret/shap/compute', {
    data: { workflow_id: jobId, model_id: modelId, group },
    timeout: 300_000,
  });
  for (let attempt = 0; res.status() === 409 && attempt < 40; attempt += 1) {
    await new Promise((r) => setTimeout(r, 6_000));
    res = await request.post('/api/interpret/shap/compute', {
      data: { workflow_id: jobId, model_id: modelId, group },
      timeout: 300_000,
    });
  }
  return res;
}

const SHOTS = process.env.JODI_SHOTS ?? '';
async function shot(page: Page, name: string) {
  if (SHOTS) await page.screenshot({ path: `${SHOTS}/${name}.png`, fullPage: true });
}

const jobs = { nested5: '', tuned5: '', full49: '', skip49: '' };
let subsetId = '';
const NESTED_MODELS = ['linear_reg', 'rand_forest', 'boost_tree', 'arima_reg', 'exp_smoothing'];
const LIN_ID = 'recipe_1_linear_reg | linear_reg';
const FOREST_ID = 'recipe_1_rand_forest | rand_forest';
const BOOST_ID = 'recipe_1_boost_tree | boost_tree';
const ETS_ID = 'recipe_1_exp_smoothing | exp_smoothing';

test.describe.configure({ mode: 'serial' });

test.describe('example-jodi real-use audit', () => {
  test.use({ viewport: { width: 1440, height: 1000 } });

  test.beforeAll(async ({ request }) => {
    test.setTimeout(600_000);
    const reuse = JSON.parse(process.env.JODI_JOBS ?? '{}') as Record<string, string>;
    subsetId = reuse.subset ?? (await uploadSubset(request));
    const specs: Record<keyof typeof jobs, unknown> = {
      nested5: runPayload(subsetId, [LINEAR, FOREST, BOOST, ARIMA, ETS]),
      tuned5: runPayload(
        subsetId,
        [{ ...FOREST, params: { trees: 100, min_n: { type: 'tune', range: [2, 20] } } }, LINEAR],
        {
          tuning: { method: 'tune_grid', grid_levels: 3 },
          cv: { type: 'time_series_cv', enabled: true, initial: 120, assess: 12, skip: 12, slices: 3, cumulative: true },
        },
      ),
      full49: runPayload(DATASET, [LINEAR]),
      skip49: runPayload(DATASET, [LINEAR, ARIMA], {}, { min_group_size: 215 }),
    };
    // skip49 starts alone, after the others end: nested-fit warnings are caught with
    // warnings.catch_warnings, which is process-global, so a run that overlaps another
    // can lose its skip warnings (observed: 39 warnings alone, 0 when started with three others).
    const first: Array<keyof typeof jobs> = ['nested5', 'tuned5', 'full49'];
    for (const key of first) jobs[key] = reuse[key] ?? (await startJob(request, specs[key]));
    for (const key of first) {
      const status = await waitJob(request, jobs[key], 540_000);
      expect(['completed', 'completed_with_errors'], `${key} run ${jobs[key]} ended ${status}`).toContain(status);
    }
    jobs.skip49 = reuse.skip49 ?? (await startJob(request, specs.skip49));
    const skipStatus = await waitJob(request, jobs.skip49, 540_000);
    expect(['completed', 'completed_with_errors'], `skip49 run ended ${skipStatus}`).toContain(skipStatus);
  });

  // ---------------------------------------------------------------- 1. Data
  test('Data: the example loads with its saved panel roles', async ({ page }) => {
    await loadExample(page);
    const state = await page.evaluate(() => JSON.parse(localStorage.getItem('workflow-storage') ?? '{}').state);
    expect(state.dataConfig.selectedFileId).toBe(DATASET);
    expect(state.dataConfig.dateColumn).toBe('date');
    expect(state.dataConfig.groupColumn).toBe('country');
    await expect(page.getByText(/13,?121 rows/).filter({ visible: true }).first()).toBeVisible({ timeout: 30_000 });
    await shot(page, '01-data');
    const noGroup = await (await page.request.get(`/api/data/validate/${DATASET}?target=value&date=date`)).json();
    expect(noGroup.warnings.map((w: { category: string }) => w.category)).toContain('repeated_dates');
  });
  // ---------------------------------------------------------------- 2. Explore
  test('Explore: correlation starts on one country, autocorrelation reads one group', async ({ page }) => {
    test.setTimeout(180_000);
    await loadExample(page);
    await page.goto('/exploration');
    await dismissTour(page);
    await expect(page.getByText('Top Correlations', { exact: true })).toBeVisible({ timeout: 90_000 });
    const rows = page.getByLabel('Correlation rows');
    await expect(rows).toBeVisible();
    await expect(rows).toContainText('Algeria');
    // 49 countries + mean + pooled are offered.
    expect(await rows.locator('option').count()).toBeGreaterThanOrEqual(49);
    await shot(page, '02-explore');
    const card = page.getByTestId('autocorrelation-card');
    await card.scrollIntoViewIfNeeded();
    await expect(card).toBeVisible({ timeout: 30_000 });
    await expect(page.getByLabel('Autocorrelation group')).toBeVisible();
    await expect(page.getByTestId('autocorrelation-summary')).toBeVisible({ timeout: 30_000 });
    await shot(page, '02-explore-acf');
  });
  // ---------------------------------------------------------------- 3. Feature Selection
  test('Feature Selection: pooled starter set + Boruta with 3 stability folds', async ({ page }) => {
    test.setTimeout(300_000);
    await loadExample(page);
    await page.goto('/feature-selection');
    await dismissTour(page);
    await expect(page.getByRole('heading', { name: 'Feature selection', level: 2 })).toBeVisible({ timeout: 60_000 });
    await page.getByTestId('fs-starter-set').click();
    const search = page.getByLabel('Search methods');
    await search.fill('step_boruta');
    await page.getByLabel('Select step_boruta').check();
    await search.fill('');
    await page.locator('#fs-stability-folds').selectOption('3');
    await page.getByTestId('fs-run').click();
    const results = page.getByTestId('fs-results-table');
    await expect(results).toBeVisible({ timeout: 240_000 });
    await expect(results.locator('tbody tr').filter({ hasText: /step_/ })).toHaveCount(6);
    // Only the two numeric per-country constants are candidates.
    await expect(page.getByTestId('fs-consensus-table').locator('tbody tr')).toHaveCount(2);
    await expect(page.getByText(/stacked them in one table/).first()).toBeVisible();
    await shot(page, '03-fs-pooled');
  });

  test('Feature Selection: per country, the per-country constants leave no candidate, so every country is skipped', async ({ page }) => {
    test.setTimeout(300_000);
    await loadExample(page);
    await page.goto('/feature-selection');
    await dismissTour(page);
    await expect(page.getByRole('heading', { name: 'Feature selection', level: 2 })).toBeVisible({ timeout: 60_000 });
    await page.getByTestId('fs-starter-set').click();
    await page.getByTestId('fs-per-group-toggle').check();
    const picker = page.getByTestId('fs-group-picker');
    await expect(picker).toBeVisible({ timeout: 30_000 });
    await expect(picker.locator('input[type="checkbox"]')).toHaveCount(49);
    await page.getByTestId('fs-per-group-controls').getByRole('button', { name: 'None', exact: true }).click();
    for (const c of SUBSET_COUNTRIES) await picker.getByLabel(`Group ${c}`, { exact: true }).check();
    await expect(page.getByTestId('fs-task-count')).toContainText('25 tasks', { timeout: 30_000 });
    await page.getByTestId('fs-run').click();
    // The only candidates, mean_production and pct_zero, hold one value per country, so no
    // country has a column a method could rank: every picked country is skipped with that
    // reason, and nothing is offered to Apply.
    for (const c of SUBSET_COUNTRIES) {
      await expect(
        page.getByText(new RegExp(`${c}: every candidate column has a single value in this group`)).first(),
      ).toBeVisible({ timeout: 240_000 });
    }
    await expect(page.getByText(/No group was run\. Every picked group was skipped/)).toBeVisible();
    await expect(page.getByTestId('fs-group-matrix')).toHaveCount(0);
    await shot(page, '03-fs-per-group');
  });

  test('DEFECT Feature Selection: per country, methods keep a column that is constant in every group', async ({
    request,
  }) => {
    test.fail(true, 'step_vif / step_select_corr / step_select_lasso / step_filter_rf_importance keep a zero-variance column and vote for it');
    const res = await request.post('/api/feature-selection/run', {
      data: {
        file_id: DATASET,
        outcome: 'value',
        date_column: 'date',
        group_column: 'country',
        per_group: true,
        groups: ['Norway', 'Brazil'],
        methods: ['step_zv', 'step_vif', 'step_select_corr', 'step_select_lasso', 'step_filter_rf_importance'].map(
          (step) => ({ step }),
        ),
      },
    });
    expect(res.ok(), await res.text()).toBeTruthy();
    const body = await res.json();
    const norway = (body.groups as Array<{ group: string; results: Row[] }>).find((g) => g.group === 'Norway')!;
    const zv = norway.results.find((r) => r.step === 'step_zv')!;
    // Precondition: step_zv finds both candidates constant within Norway.
    expect(zv.dropped).toEqual(expect.arrayContaining(['mean_production', 'pct_zero']));
    // A constant column cannot be selected on its relation to the outcome.
    const cross = (body.cross_group_consensus as Row[]).find((r) => r.column === 'mean_production')!;
    expect(cross.n_groups_kept, JSON.stringify(norway.results.map((r) => [r.step, r.kept]))).toBe(0);
  });

  // ---------------------------------------------------------------- 4. Build & Execute
  test('Build: the builder opens on the example and shows its recipe formula', async ({ page }) => {
    await loadExample(page);
    await page.goto('/workflow/build');
    await dismissTour(page);
    await expect(page.getByTestId('builder-header')).toBeVisible({ timeout: 30_000 });
    await expect(page.locator('#section-execute')).toBeVisible({ timeout: 30_000 });
    await shot(page, '04-build');
    const formula = await page.evaluate(
      () => JSON.parse(localStorage.getItem('workflow-storage') ?? '{}').state?.recipes?.[0]?.formula ?? null,
    );
    console.log('BUILD FORMULA', formula);
  });

  test('Build: the nested run has one finite test RMSE per model per country', async ({ request }) => {
    const rows = statRows(await (await request.get(`/api/results/${jobs.nested5}/stats`)).json());
    const testRmse = rows.filter((r) => r.metric === 'rmse' && r.split === 'test');
    expect(testRmse).toHaveLength(NESTED_MODELS.length * SUBSET_COUNTRIES.length);
    for (const r of testRmse) expect(Number.isFinite(Number(r.value)), JSON.stringify(r)).toBeTruthy();
    expect(new Set(testRmse.map((r) => r.group))).toEqual(new Set(SUBSET_COUNTRIES));
    // The 49-country run fits every country.
    const full = statRows(await (await request.get(`/api/results/${jobs.full49}/stats`)).json());
    expect(new Set(full.filter((r) => r.split === 'test').map((r) => r.group)).size).toBe(49);
  });

  test('DEFECT Build: loading a saved example leaves the recipe on "outcome ~ ." and blocks Start Workflow', async ({
    page,
  }) => {
    await loadExample(page);
    await page.goto('/workflow/build');
    await dismissTour(page);
    await expect(page.locator('#section-execute')).toBeVisible({ timeout: 30_000 });
    // Observed: "Fix: Recipe "Basic Recipe": Outcome variable 'outcome' not found in data columns".
    await expect(page.getByText(/Outcome variable 'outcome' not found/)).toHaveCount(0, { timeout: 5_000 });
  });

  test('DEFECT Build: a nested recipe that lags the outcome fits constant forecasts and says nothing', async ({
    request,
  }) => {
    test.fail(true, '_fit_single_group preps on predictors only (the per-country constants make the group multivariate), so step_lag(value) is dropped');
    const result = await resultOf(request, jobs.nested5);
    const outputs = result.outputs as Row[];
    const norway = (id: string) =>
      outputs.filter((r) => r.group === 'Norway' && r.model_id === id && r.split === 'test').map((r) => Number(r.fitted));
    // Observed: every Norway test prediction of linear_reg is 2039.72 (the training mean), and of boost_tree 2039.72.
    expect(new Set(norway(LIN_ID).map((v) => v.toFixed(2))).size, 'distinct linear_reg test predictions').toBeGreaterThan(1);
    const terms = (result.coefficients as Row[])
      .filter((r) => r.group === 'Norway' && r.model_id === LIN_ID)
      .map((r) => String(r.variable));
    expect(terms).toEqual(expect.arrayContaining(['value_lag_1', 'value_lag_12']));
    // A run that dropped a step the user asked for should say so before or after Run.
    const validate = await request.post('/api/workflow/validate', {
      data: runPayload(subsetId, [LINEAR, BOOST]),
    });
    const body = await validate.json();
    const warned = JSON.stringify([body.warnings, result.workflow_errors, (result.metadata as Row).warnings]);
    expect(warned).toMatch(/lag/i);
  });

  test('DEFECT Build: the 80/20 time split cuts each country at a different row, so min_group_size skips by alphabet', async ({
    request,
  }) => {
    const outputs = (await resultOf(request, jobs.full49)).outputs as Row[];
    const lastTrain = new Map<string, string>();
    for (const r of outputs) {
      if (r.model_id !== LIN_ID || r.split !== 'train') continue;
      const g = String(r.group);
      const d = String(r.date);
      if (!lastTrain.has(g) || d > lastTrain.get(g)!) lastTrain.set(g, d);
    }
    // Observed: 2019-11-01 for Algeria..Canada, 2019-10-01 for China..Yemen.
    expect(new Set(lastTrain.values()).size, JSON.stringify(Object.fromEntries(lastTrain))).toBe(1);
  });

  test('Tuning: the tuned nested run reports a finite pooled CV RMSE', async ({ page, request }) => {
    test.setTimeout(180_000);
    const rows = statRows(await (await request.get(`/api/results/${jobs.tuned5}/stats`)).json());
    const cv = rows.filter((r) => r.metric === 'rmse' && r.split === 'cv');
    expect(cv.length).toBeGreaterThan(0);
    for (const r of cv) expect(Number.isFinite(Number(r.value))).toBeTruthy();
    const meta = (await resultOf(request, jobs.tuned5)).metadata as { warnings?: string[] };
    expect((meta.warnings ?? []).join(' ')).toMatch(/tuned once on folds pooled across all groups/);
    await openJob(page, jobs.tuned5, '/dashboard/tuning', ['rand_forest', 'linear_reg']);
    await expect(page.getByText('Selected configuration').first()).toBeVisible({ timeout: 90_000 });
    await shot(page, '04-tuning');
  });

  // ---------------------------------------------------------------- 5. Compare
  test('Compare: five models on five countries, pair test and all-pairs matrix within one country', async ({
    page,
    request,
  }) => {
    test.setTimeout(180_000);
    await openJob(page, jobs.nested5, '/dashboard/comparison', NESTED_MODELS);
    await expect(page.getByText('Summary Statistics', { exact: true })).toBeVisible({ timeout: 90_000 });
    for (const id of NESTED_MODELS) await expect(page.getByText(new RegExp(`recipe_1_${id}`)).filter({ visible: true }).first()).toBeVisible();
    await expect(page.getByText('Pairwise Significance', { exact: true })).toBeVisible();
    await shot(page, '05-compare');
    const pooled = await request.get(`/api/results/${jobs.nested5}/diebold-mariano/matrix`);
    expect(pooled.status()).toBe(422);
    const norway = await request.get(`/api/results/${jobs.nested5}/diebold-mariano/matrix?group=Norway`);
    expect(norway.ok(), await norway.text()).toBeTruthy();
    const body = await norway.json();
    console.log('DM NORWAY', JSON.stringify(body.pairs).slice(0, 1500));
    expect(body.pairs).toHaveLength(10);
    await page.getByRole('button', { name: 'Test all pairs', exact: true }).click();
    await expect(page.getByText(/p-value|adjusted/i).first()).toBeVisible({ timeout: 60_000 });
    await shot(page, '05-compare-matrix');
  });

  test('Compare: a nested ARIMA + ETS ensemble scores every country', async ({ request }) => {
    test.setTimeout(180_000);
    const res = await request.post('/api/stacks/ensemble', {
      data: { workflow_id: jobs.nested5, model_ids: ['recipe_1_arima_reg', 'recipe_1_exp_smoothing'], kind: 'nested' },
      timeout: 170_000,
    });
    expect(res.ok(), await res.text()).toBeTruthy();
    const body = await res.json();
    expect(body.weights).toHaveLength(10);
    const accuracy = body.accuracy as Row[];
    expect(new Set(accuracy.map((r) => r.country))).toEqual(new Set(SUBSET_COUNTRIES));
    for (const r of accuracy) expect(Number.isFinite(Number(r.rmse)), JSON.stringify(r)).toBeTruthy();
  });

  test('Compare: Stacking sub-tab opens on the nested run', async ({ page }) => {
    await openJob(page, jobs.nested5, '/dashboard/comparison', NESTED_MODELS);
    await expect(page.getByText('Summary Statistics', { exact: true })).toBeVisible({ timeout: 90_000 });
    await page.getByRole('button', { name: 'Stacking', exact: true }).first().click();
    await expect(page.getByText(/ensemble|stack/i).filter({ visible: true }).nth(1)).toBeVisible({ timeout: 60_000 });
    await page.waitForTimeout(3_000);
    await shot(page, '05-stacking');
  });

  test('Compare: the 49-country run opens and its leaderboard lists one model', async ({ page }) => {
    test.setTimeout(180_000);
    const t0 = Date.now();
    await openJob(page, jobs.full49, '/dashboard/comparison', ['linear_reg']);
    await expect(page.getByText('Summary Statistics', { exact: true })).toBeVisible({ timeout: 120_000 });
    console.log('FULL49 compare open ms', Date.now() - t0);
    await page.getByText('Summary Statistics', { exact: true }).scrollIntoViewIfNeeded();
    await shot(page, '05-compare-49');
    const lb = page.getByText(/leaderboard/i).filter({ visible: true }).first();
    if (await lb.isVisible().catch(() => false)) {
      await lb.scrollIntoViewIfNeeded();
      await page.mouse.wheel(0, 400);
      await shot(page, '05-compare-49-leaderboard');
    }
  });

  test('Compare: with min_group_size 215 every country is below it, so each is fitted alone and the run says so once', async ({
    page,
    request,
  }) => {
    test.setTimeout(180_000);
    // The time split cuts every country on the same date, so each has 214 training rows after
    // the lag rows are dropped. Every group is below 215: none is skipped, each is prepped on its
    // own rows, and one notice says so. (The old row-count cut gave 10 countries 215 rows and
    // skipped the other 39 by alphabet.)
    const rows = statRows(await (await request.get(`/api/results/${jobs.skip49}/stats`)).json());
    expect(new Set(rows.filter((r) => r.split === 'test').map((r) => r.group)).size).toBe(49);
    const errors = (await resultOf(request, jobs.skip49)).workflow_errors as Array<{ error: string; kind: string }>;
    expect(errors.filter((e) => /Skipping this group/.test(e.error))).toHaveLength(0);
    expect(errors.filter((e) => e.kind === 'warning' && /Every group is below min_group_size=215/.test(e.error))).toHaveLength(1);
    await openJob(page, jobs.skip49, '/dashboard/comparison', ['linear_reg', 'arima_reg']);
    await expect(page.getByText('Summary Statistics', { exact: true })).toBeVisible({ timeout: 90_000 });
    await expect(page.getByTestId('run-issues-banner')).toContainText('Every group is below min_group_size=215');
    await shot(page, '05-compare-skip');
  });

  test('DEFECT Compare: Diebold-Mariano calls two near-identical constant forecasts significantly different', async ({
    request,
  }) => {
    test.fail(true, 'dm_test runs on loss differences of ~1e-5 KBD (float32 vs float64 of the same mean) and reports p = 0');
    const res = await request.get(
      `/api/results/${jobs.nested5}/diebold-mariano?model_a=${encodeURIComponent(LIN_ID)}&model_b=${encodeURIComponent(BOOST_ID)}&group=Norway`,
    );
    expect(res.ok(), await res.text()).toBeTruthy();
    const outputs = (await resultOf(request, jobs.nested5)).outputs as Row[];
    const preds = (id: string) =>
      outputs.filter((r) => r.group === 'Norway' && r.model_id === id && r.split === 'test').map((r) => Number(r.fitted));
    const a = preds(LIN_ID);
    const b = preds(BOOST_ID);
    const maxGap = Math.max(...a.map((v, i) => Math.abs(v - b[i])));
    expect(maxGap, 'precondition: the two forecasts differ by less than 0.001 KBD').toBeLessThan(1e-3);
    const body = await res.json();
    // Observed: statistic 19.6, p_value 0, significant true.
    expect(body.significant === true && body.status !== 'refused', JSON.stringify(body)).toBeFalsy();
  });

  test('DEFECT Compare: a country whose test window is all zeros scores 100% directional accuracy', async ({ request }) => {
    test.fail(true, 'mda on a flat (all-zero) actual series is reported as 100% instead of undefined');
    const rows = statRows(await (await request.get(`/api/results/${jobs.full49}/stats`)).json());
    const cuba = rows.filter((r) => r.group === 'Cuba' && r.split === 'test');
    expect(cuba.find((r) => r.metric === 'smape')?.value, 'precondition: actuals are all zero').toBe(200);
    expect(cuba.find((r) => r.metric === 'mda')?.value ?? null).toBeNull();
  });

  // ---------------------------------------------------------------- 6. Details / Explain
  test('Model Details: residual diagnostics for one country', async ({ page }) => {
    await openJob(page, jobs.nested5, '/dashboard/details', NESTED_MODELS);
    await expect(page.getByText('Selected Model', { exact: true })).toBeVisible({ timeout: 90_000 });
    await expect(page.getByText('Residual Diagnostics', { exact: true })).toBeVisible({ timeout: 30_000 });
    await shot(page, '06-details');
  });

  test('Explain: SHAP for the forest in Norway, then Relationships and the Story', async ({ page, request }) => {
    test.setTimeout(420_000);
    const etsStatus = await request.post('/api/interpret/shap/status', {
      data: { workflow_id: jobs.nested5, model_id: ETS_ID, group: 'Norway' },
    });
    expect((await etsStatus.json()).state).toBe('unsupported');
    const computed = await computeShap(request, jobs.nested5, FOREST_ID, 'Norway');
    expect(computed.ok(), await computed.text()).toBeTruthy();

    await openJob(page, jobs.nested5, '/dashboard/explain', NESTED_MODELS);
    await expect(page.getByText('Selected Model', { exact: true })).toBeVisible({ timeout: 90_000 });
    const picker = page.getByText('Selected Model', { exact: true }).locator('xpath=..').locator('select').first();
    const forest = (await picker.locator('option').allTextContents()).find((o) => o.includes('rand_forest (Norway)'))!;
    await picker.selectOption({ label: forest });
    await expect(page.locator('.js-plotly-plot').first()).toBeVisible({ timeout: 150_000 });
    await shot(page, '06-shap');

    await page.getByRole('button', { name: 'Relationships', exact: true }).click();
    const generate = page.getByRole('button', { name: 'Generate', exact: true });
    if (await generate.isVisible({ timeout: 15_000 }).catch(() => false)) await generate.click();
    await page.waitForTimeout(8_000);
    await shot(page, '06-relationships');
    await page.getByRole('button', { name: 'Story', exact: true }).click();
    await page.getByRole('button', { name: 'Generate', exact: true }).click();
    await page.waitForTimeout(20_000);
    await shot(page, '06-story');
  });

  test('DEFECT Explain: SHAP computed for one country of a nested run explains every country with one model', async ({
    request,
  }) => {
    test.setTimeout(420_000);
    const computed = await computeShap(request, jobs.nested5, FOREST_ID, 'Norway');
    expect(computed.ok(), await computed.text()).toBeTruthy();
    // Observed: {"group": null, "n_observations": 100}.
    expect((await computed.json()).group).toBe('Norway');
    const rows = (await resultOf(request, jobs.nested5)).shap_values as Row[];
    const forest = rows.filter((r) => r.model_id === 'recipe_1_rand_forest');
    // Observed: rows of all five countries, each "predicted" 2035.49 (Brazil's forest).
    expect(new Set(forest.map((r) => r.row_group ?? r.group))).toEqual(new Set(['Norway']));
  });

  test('DEFECT Explain: the Story calls two zero-importance constants "PREDICTIVE" key drivers', async ({ page }) => {
    test.setTimeout(240_000);
    test.fail(true, 'mean_production / pct_zero are constant within Norway (importance 0) but the Story ranks them as predictive drivers');
    await openJob(page, jobs.nested5, '/dashboard/explain', NESTED_MODELS);
    await expect(page.getByText('Selected Model', { exact: true })).toBeVisible({ timeout: 90_000 });
    const picker = page.getByText('Selected Model', { exact: true }).locator('xpath=..').locator('select').first();
    const forest = (await picker.locator('option').allTextContents()).find((o) => o.includes('rand_forest (Norway)'))!;
    await picker.selectOption({ label: forest });
    await page.getByRole('button', { name: 'Story', exact: true }).click();
    await page.getByRole('button', { name: 'Generate', exact: true }).click();
    const drivers = page.getByText('Key Drivers', { exact: true }).locator('xpath=../..');
    await expect(drivers).toContainText('mean_production', { timeout: 120_000 });
    await expect(drivers.getByText('PREDICTIVE', { exact: true })).toHaveCount(0);
  });

  // ---------------------------------------------------------------- 7. Forecast / What-If / Optimise
  test('Forecast: 12 steps for the linear model of one country, holding its predictors', async ({ page, request }) => {
    test.setTimeout(240_000);
    const inputs = await request.post('/api/forecast/inputs', {
      data: { workflow_id: jobs.nested5, horizon: 6, model_id: LIN_ID, group: 'Norway' },
    });
    console.log('FORECAST INPUTS', inputs.status(), (await inputs.text()).slice(0, 800));
    await openJob(page, jobs.nested5, '/dashboard/forecast', NESTED_MODELS);
    const generate = page.getByRole('button', { name: 'Generate Forecast' });
    await expect(generate).toBeVisible({ timeout: 60_000 });
    await generate.click();
    // The linear model needs future predictor values; the panel offers to hold them (isVisible does not wait).
    const hold = page.getByLabel('Hold each predictor at its last value').first();
    await expect(hold).toBeVisible({ timeout: 60_000 });
    await hold.check();
    await generate.click();
    await shot(page, '07-forecast');
    await expect(page.getByTestId('forecast-result-horizon')).toContainText('steps', { timeout: 120_000 });
  });

  test('DEFECT Forecast: a nested model forecasts from the training cut, inside the observed data', async ({
    request,
  }) => {
    test.fail(true, 'The forecast origin is the end of the training split (2019-09), not the last observed date (2024-06)');
    const inputs = await request.post('/api/forecast/inputs', {
      data: { workflow_id: jobs.nested5, horizon: 3, model_id: LIN_ID, group: 'Norway' },
    });
    expect(inputs.ok(), await inputs.text()).toBeTruthy();
    const body = await inputs.json();
    // Observed: group_column null, last_date 2019-09-01.
    expect(body.group_column, JSON.stringify(body)).toBe('country');
    expect(body.future_dates[0] > '2024-06-01', JSON.stringify(body.future_dates)).toBeTruthy();
  });

  test('What-If: moving mean_production for one country', async ({ page }) => {
    test.setTimeout(180_000);
    await openJob(page, jobs.nested5, '/dashboard/whatif', NESTED_MODELS);
    await expect(page.getByText('What-If Analysis', { exact: true })).toBeVisible({ timeout: 60_000 });
    await page.waitForTimeout(5_000);
    await shot(page, '07-whatif-open');
    const box = page.getByLabel('mean_production value', { exact: true });
    await expect(box).toBeVisible({ timeout: 60_000 });
    await box.fill('2500');
    await box.press('Enter');
    await expect(page.getByText('vs Baseline').first()).toBeVisible({ timeout: 60_000 });
    await shot(page, '07-whatif');
  });

  test('Optimise: the linear model lags value, so the search is refused with the reason', async ({ page }) => {
    test.setTimeout(180_000);
    await openJob(page, jobs.nested5, '/dashboard/optimise', NESTED_MODELS);
    const tab = page.getByTestId('optimise-tab');
    await expect(tab).toBeVisible({ timeout: 60_000 });
    const picker = tab.getByLabel('Select model to optimise');
    const linear = (await picker.locator('option').allTextContents()).find((o) => o.includes('linear_reg'))!;
    await picker.selectOption({ label: linear });
    const panel = tab.getByTestId('optimise-panel');
    await panel.getByLabel('Include mean_production', { exact: true }).check();
    await shot(page, '07-optimise-setup');
    await panel.getByTestId('optimise-run').click();
    // The recipe lags the outcome, which one baseline row cannot supply: the route refuses and
    // says why instead of returning predict()'s generic failure.
    await expect(panel.getByText(/builds features from the outcome 'value'/)).toBeVisible({ timeout: 120_000 });
    await expect(panel.getByTestId('optimise-result')).toHaveCount(0);
    await shot(page, '07-optimise');
  });

  // ---------------------------------------------------------------- 8. Reports
  test('Reports: Model Comparison template exports HTML on the nested run', async ({ page }) => {
    test.setTimeout(180_000);
    await openJob(page, jobs.nested5, '/dashboard/reports', NESTED_MODELS);
    await expect(page.getByText('Choose a Template', { exact: true })).toBeVisible({ timeout: 60_000 });
    await expect(page.getByRole('button', { name: /export report/i })).toBeEnabled({ timeout: 60_000 });
    const gallery = page.getByText('Choose a Template', { exact: true }).locator('xpath=..');
    await gallery.getByRole('button', { name: /^Model Comparison/ }).click();
    await expect(page.locator('.ipad-tile-grid')).toBeVisible({ timeout: 15_000 });
    await page.waitForTimeout(4_000);
    await shot(page, '08-reports');
    await page.getByRole('button', { name: /export report/i }).click();
    const [download] = await Promise.all([
      page.waitForEvent('download', { timeout: 60_000 }),
      page.getByRole('button', { name: /^HTML/ }).first().click(),
    ]);
    expect(download.suggestedFilename()).toMatch(/\.html$/);
    if (SHOTS) await download.saveAs(`${SHOTS}/08-report.html`);
  });

  test('Reports: header Export snapshot answers on the nested run', async ({ request }) => {
    const res = await request.post('/api/export/dashboard-snapshot', { data: { job_id: jobs.nested5 } });
    expect(res.ok(), await res.text()).toBeTruthy();
    const html = await res.text();
    expect(html).toContain('<html');
    expect(html).toContain('recipe_1_exp_smoothing');
  });

  test('DEFECT Reports: the header Export snapshot of a nested run shows one country as every model\'s metrics', async ({
    request,
  }) => {
    const res = await request.post('/api/export/dashboard-snapshot', { data: { job_id: jobs.nested5 } });
    expect(res.ok()).toBeTruthy();
    const html = await res.text();
    const rows = statRows(await (await request.get(`/api/results/${jobs.nested5}/stats`)).json());
    const usa = rows.find(
      (r) => r.model_id === LIN_ID && r.metric === 'rmse' && r.split === 'test' && r.group === 'United States of America',
    )!;
    // Precondition: the snapshot's linear_reg RMSE is the USA value (observed 5146.2655).
    expect(html).toContain(Number(usa.value).toFixed(4));
    // A nested snapshot must say which country a number belongs to.
    expect(html).toContain('Norway');
  });

  test('DEFECT P7: Reports never names the 39 countries the run skipped', async ({ page }) => {
    test.fail(true, 'The Reports page does not render RunIssuesBanner or any workflow warning');
    await openJob(page, jobs.skip49, '/dashboard/reports', ['linear_reg', 'arima_reg']);
    await expect(page.getByText('Choose a Template', { exact: true })).toBeVisible({ timeout: 60_000 });
    await expect(page.getByText(/China/).first()).toBeVisible({ timeout: 15_000 });
  });

  test('DEFECT P7: the header Export snapshot of the skip run says nothing about the 39 skipped countries', async ({
    request,
  }) => {
    const res = await request.post('/api/export/dashboard-snapshot', { data: { job_id: jobs.skip49 } });
    expect(res.ok(), await res.text()).toBeTruthy();
    expect(await res.text()).toMatch(/China|skipp/i);
  });

  // ---------------------------------------------------------------- 9. Experiments
  test('Experiments: the run is listed, can be named and reopened', async ({ page }) => {
    test.setTimeout(180_000);
    await openJob(page, jobs.nested5, '/dashboard/experiments', NESTED_MODELS);
    const tab = page.getByTestId('experiments-tab');
    await expect(tab).toBeVisible({ timeout: 90_000 });
    const row = tab.locator(`[data-testid="experiments-row"][data-job-id="${jobs.nested5}"]`);
    await expect(row).toBeVisible({ timeout: 60_000 });
    await expect(row).toContainText('exp_smoothing');
    await row.getByRole('button', { name: /^(Name|Rename) run of/ }).click();
    await row.getByRole('textbox').fill('jodi audit nested5');
    await row.getByRole('button', { name: 'Save the name' }).click();
    await expect(row.getByTestId('experiments-name')).toHaveText('jodi audit nested5', { timeout: 15_000 });
    await shot(page, '09-experiments');
    await row.getByRole('button', { name: /^Reopen run of/ }).click();
    await expect(page.getByText('Summary Statistics', { exact: true })).toBeVisible({ timeout: 90_000 });
  });

  test('DEFECT Experiments: a run on a session-only upload has no data file name', async ({ request }) => {
    test.fail(true, 'run_history reads the name from the saved-dataset sidecar, which a save=false upload never writes');
    const res = await request.get(`/api/experiments/runs/${jobs.nested5}`);
    expect(res.ok(), await res.text()).toBeTruthy();
    const body = await res.json();
    expect(body.data_file_name ?? body.run?.data_file_name).toBe('jodi_crude_5.csv');
  });

});
