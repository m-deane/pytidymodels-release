import { expect, test, type APIRequestContext, type Page } from '@playwright/test';

/**
 * Real-use audit of two bundled examples, run end to end against the live
 * servers (nothing stubbed):
 *
 * - example-airpassengers: univariate monthly series (144 rows). Time-series
 *   models (ETS, Prophet, ARIMA with the builder's defaults), a lag recipe
 *   (step_lag 1,12 + step_naomit) for the regression models, and a PyMC
 *   linear model with MCMC knobs.
 * - example-boston_housing: cross-sectional regression (506 rows, random
 *   split): Feature Selection, a run built in the builder, a tuned run.
 *
 * Heavy runs are submitted through /api/workflow/run to save time; each tab
 * is then opened in the browser the way a returning user would. Tests named
 * "DEFECT" are marked test.fail(): they assert the correct behaviour, fail
 * today and will pass once the defect is fixed (then drop the .fail()).
 */



// Set AB_SHOW_DEFECTS=1 to run the DEFECT tests as ordinary tests and read why each fails.
const EXPECT_DEFECTS = process.env.AB_SHOW_DEFECTS !== '1';

// The flow tests share jobs, so they run serially; with AB_SHOW_DEFECTS=1 each DEFECT test runs
// on its own (a failure does not skip the rest) and AB_BOSTON_JOB names a finished boston run.
test.describe.configure({ mode: EXPECT_DEFECTS ? 'serial' : 'default' });

const AIR = 'example-airpassengers';
const BOSTON = 'example-boston_housing';

interface ModelCfg {
  name: string;
  model_type: string;
  engine: string;
  params: Record<string, unknown>;
}

interface RunCfg {
  fileId: string;
  roles: Record<string, unknown>;
  formula: string;
  models: ModelCfg[];
  steps?: Array<Record<string, unknown>>;
  split?: Record<string, unknown>;
  tuning?: Record<string, unknown>;
  cv?: Record<string, unknown>;
}

function payload(cfg: RunCfg) {
  return {
    data_file_id: cfg.fileId,
    column_roles: cfg.roles,
    split_config: cfg.split ?? { type: 'initial_time_split', prop: 0.8 },
    recipes: [{ name: 'base', formula: cfg.formula, steps: cfg.steps ?? [] }],
    models: cfg.models,
    workflow_set: { mode: 'cross', fit_mode: 'standard', per_group_prep: true },
    tuning: cfg.tuning ?? { method: 'none' },
    cv: cfg.cv ?? { type: 'vfold_cv', v: 2, enabled: false },
    metrics: { primary: 'rmse', all: ['rmse', 'mae', 'rsq'] },
    execution: { n_jobs: 1, generate_shap: false, random_seed: 1 },
  };
}

async function submit(request: APIRequestContext, cfg: RunCfg): Promise<string> {
  // /api/workflow/run allows 10 requests a minute per client, shared with anyone else on the server.
  for (let attempt = 0; ; attempt++) {
    const res = await request.post('/api/workflow/run', { data: payload(cfg) });
    if (res.status() === 429 && attempt < 8) {
      await new Promise((r) => setTimeout(r, 15_000));
      continue;
    }
    expect(res.ok(), await res.text()).toBeTruthy();
    return (await res.json()).job_id as string;
  }
}

async function waitJob(request: APIRequestContext, jobId: string, maxMs = 600_000) {
  const t0 = Date.now();
  let body: Record<string, unknown> = {};
  while (Date.now() - t0 < maxMs) {
    body = await (await request.get(`/api/workflow/status/${jobId}`)).json();
    if (['completed', 'completed_with_errors', 'failed', 'cancelled'].includes(String(body.status))) return body;
    await new Promise((r) => setTimeout(r, 2000));
  }
  throw new Error(`job ${jobId} did not finish: ${JSON.stringify(body)}`);
}

async function testStats(request: APIRequestContext, jobId: string) {
  const rows = (await (await request.get(`/api/results/${jobId}/stats`)).json()) as Array<Record<string, unknown>>;
  return rows.filter((r) => r.split === 'test');
}

const LAG_STEPS = [
  { type: 'step_lag', params: { lags: '1,12' }, columns: { selector: 'all_numeric' } },
  { type: 'step_naomit', params: {}, columns: {} },
];
const AIR_ROLES = { target: 'passengers', date: 'date', predictors: [] };
const BOSTON_ROLES = { target: 'medv', predictors: [] };

// The builder's default parameter values for the three models its gallery
// recommends for this file (captured from the payload the UI sends).
const UI_ARIMA: ModelCfg = {
  name: 'ARIMA',
  model_type: 'arima_reg',
  engine: 'auto_arima',
  params: {
    non_seasonal_differences: 0,
    seasonal_ar: 0,
    seasonal_differences: 0,
    seasonal_ma: 0,
    seasonal_period: 1,
  },
};
const UI_ETS: ModelCfg = {
  name: 'ETS',
  model_type: 'exp_smoothing',
  engine: 'statsmodels',
  params: { error: 'additive', trend: 'additive', season: 'additive', seasonal_period: 12 },
};
const UI_PROPHET: ModelCfg = {
  name: 'Prophet',
  model_type: 'prophet_reg',
  engine: 'prophet',
  params: { growth: 'linear', seasonality_mode: 'additive' },
};

const jobs: Record<string, string> = {};
const status: Record<string, Record<string, unknown>> = {};
const uploadsToRemove = new Set<string>();

test.beforeAll(async ({ playwright }, info) => {
  test.setTimeout(720_000);
  const request = await playwright.request.newContext({ baseURL: info.project.use.baseURL });
  const specs: Record<string, RunCfg> = {
    airTs: { fileId: AIR, roles: AIR_ROLES, formula: 'passengers ~ .', models: [UI_ARIMA, UI_ETS, UI_PROPHET] },
    airLag: {
      fileId: AIR,
      roles: AIR_ROLES,
      formula: 'passengers ~ .',
      steps: LAG_STEPS,
      models: [
        { name: 'Linear (lags)', model_type: 'linear_reg', engine: 'sklearn', params: {} },
        { name: 'Random Forest (lags)', model_type: 'rand_forest', engine: 'sklearn', params: { trees: 100 } },
        UI_PROPHET,
      ],
    },
    pymcKnobs: {
      fileId: AIR,
      roles: AIR_ROLES,
      formula: 'passengers ~ .',
      steps: LAG_STEPS,
      models: [
        { name: 'Bayes LM', model_type: 'linear_reg', engine: 'pymc', params: { draws: 200, tune: 200, chains: 1 } },
      ],
    },
    tuned: {
      fileId: BOSTON,
      roles: BOSTON_ROLES,
      formula: 'medv ~ .',
      split: { type: 'initial_split', prop: 0.8 },
      models: [
        {
          name: 'Random Forest',
          model_type: 'rand_forest',
          engine: 'sklearn',
          params: { trees: 100, mtry: { type: 'tune', range: [2, 8] }, min_n: { type: 'tune', range: [2, 20] } },
        },
        { name: 'Linear', model_type: 'linear_reg', engine: 'sklearn', params: {} },
      ],
      tuning: { method: 'tune_grid', grid_levels: 3, max_grid_size: 9, enforce_max_grid_size: true },
      cv: { type: 'vfold_cv', v: 3, enabled: true },
    },
  };
  // AB_JOBS='{"airTs":"<id>",...}' reuses finished jobs (for reading DEFECT failures quickly).
  const reuse = JSON.parse(process.env.AB_JOBS ?? '{}') as Record<string, string>;
  for (const [key, cfg] of Object.entries(specs)) jobs[key] = reuse[key] ?? (await submit(request, cfg));
  for (const [key, id] of Object.entries(jobs)) status[key] = await waitJob(request, id);
  await request.dispose();
});

test.afterAll(async ({ playwright }, info) => {
  // Example-card loads write an unsaved copy of the file; remove the ones this spec made.
  const request = await playwright.request.newContext({ baseURL: info.project.use.baseURL });
  for (const id of uploadsToRemove) {
    if (!id.startsWith('example-')) await request.delete(`/api/data/datasets/${id}?delete_data=true`).catch(() => undefined);
  }
  await request.dispose();
});

// ---------------------------------------------------------------- helpers

async function freshPage(page: Page) {
  await page.addInitScript(() => {
    if (sessionStorage.getItem('__ab_seeded')) return;
    sessionStorage.setItem('__ab_seeded', '1');
    localStorage.clear();
    localStorage.setItem('onboarding-storage', JSON.stringify({ state: { hasSeenWizard: true, showWizard: false }, version: 0 }));
  });
}

async function skipTour(page: Page) {
  const skip = page.getByRole('button', { name: /skip tour/i });
  if (await skip.isVisible({ timeout: 1_500 }).catch(() => false)) await skip.click();
}

async function storeState(page: Page) {
  return page.evaluate(() => JSON.parse(localStorage.getItem('workflow-storage') ?? '{}').state);
}

/** Data tab > Dataset library > Saved Datasets > "Load" on the row whose file_id is `id`. */
async function loadSaved(page: Page, id: string) {
  await page.goto('/workflow/data');
  await skipTour(page);
  await expect(page.locator('details').filter({ hasText: 'Dataset library' }).first()).toBeAttached({ timeout: 60_000 });
  await page.evaluate(() =>
    document.querySelectorAll('details').forEach((d) => {
      if (d.textContent?.includes('Dataset library')) d.open = true;
    }),
  );
  const row = page.locator(`[data-testid="saved-dataset-row"][title="file_id: ${id}"]`);
  await row.scrollIntoViewIfNeeded();
  await row.getByRole('button', { name: /^Load/ }).click();
  await page.waitForFunction(
    (want) => JSON.parse(localStorage.getItem('workflow-storage') ?? '{}')?.state?.dataConfig?.selectedFileId === want,
    id,
    { timeout: 60_000 },
  );
}

/** Data tab > Example datasets card (the path a new user takes). Returns the stored file id. */
async function loadExampleCard(page: Page, fileName: string): Promise<string> {
  await page.goto('/workflow/data');
  await skipTour(page);
  await page.getByRole('button', { name: new RegExp(`^${fileName.replace('.', '\\.')}\\s+beginner`) }).click();
  await page.waitForFunction(
    () => Boolean(JSON.parse(localStorage.getItem('workflow-storage') ?? '{}')?.state?.dataConfig?.outcomeColumn),
    undefined,
    { timeout: 60_000 },
  );
  const id = (await storeState(page)).dataConfig.selectedFileId as string;
  uploadsToRemove.add(id);
  return id;
}

/** Open a dashboard tab with `jobId` as the only run in history. */
async function openRun(page: Page, jobId: string, urlPath: string) {
  await page.addInitScript((id) => {
    if (sessionStorage.getItem('__ab_run')) return;
    sessionStorage.setItem('__ab_run', '1');
    localStorage.setItem('onboarding-storage', JSON.stringify({ state: { hasSeenWizard: true, showWizard: false }, version: 0 }));
    localStorage.setItem(
      'workflow-storage',
      JSON.stringify({
        state: {
          workflowHistory: [
            {
              id,
              name: 'airpassengers-boston audit',
              timestamp: new Date().toISOString(),
              status: 'completed',
              duration: 1,
              numWorkflows: 3,
              numModels: 3,
              recipes: ['base'],
              models: ['x'],
              tuningMethod: 'none',
            },
          ],
        },
        version: 0,
      }),
    );
    localStorage.removeItem('results-storage');
    localStorage.removeItem('report-tile-storage');
  }, jobId);
  await page.goto(urlPath);
  await skipTour(page);
}

let builtBostonJob = process.env.AB_BOSTON_JOB ?? '';
let bostonFileId = '';

// ------------------------------------------------------------------ flow

test('1 Data: airpassengers loads from Saved Datasets with its roles and passes validation', async ({ page }) => {
  await freshPage(page);
  await loadSaved(page, AIR);
  const state = await storeState(page);
  expect(state.dataConfig.outcomeColumn).toBe('passengers');
  expect(state.dataConfig.dateColumn).toBe('date');
  await expect(page.getByText('Data validation passed', { exact: false }).first()).toBeVisible({ timeout: 30_000 });
  await expect(page.getByText('monthly frequency').first()).toBeVisible();
  await expect(page.getByText('144 rows · 2 columns · no missing values')).toBeVisible();
});

test('2 Explore: profile, ACF and statistical tests on airpassengers', async ({ page }) => {
  test.setTimeout(180_000);
  await freshPage(page);
  await loadSaved(page, AIR);
  await page.locator('button[data-nav-id="explore"]').first().click();
  await expect(page).toHaveURL(/\/exploration/);
  await expect(page.getByText('Scatter Plot Explorer').first()).toBeVisible({ timeout: 60_000 });
  await expect(page.getByText('1949-01 to 1960-12')).toBeVisible({ timeout: 30_000 });
  await expect(page.getByText(/passengers: 144 values/)).toBeVisible({ timeout: 30_000 });
  await page.getByRole('button', { name: 'Run Tests' }).click();
  await expect(page.getByText('6 tests completed')).toBeVisible({ timeout: 60_000 });
  await expect(page.getByText('Series is non-stationary (has unit root)')).toBeVisible();
});

test('3 Feature Selection + Build: boston starter set with 3 stability folds, Apply, then a builder run', async ({ page, request }) => {
  test.setTimeout(420_000);
  await freshPage(page);
  bostonFileId = await loadExampleCard(page, 'boston_housing.csv');

  await page.goto('/feature-selection');
  await skipTour(page);
  await page.getByTestId('fs-source-select').selectOption('workflow');
  await expect(page.getByTestId('fs-outcome-select')).toHaveValue('medv', { timeout: 30_000 });
  await page.getByTestId('fs-starter-set').click();
  await page.locator('#fs-stability-folds').selectOption('3');
  await page.getByTestId('fs-run').click();
  const results = page.getByTestId('fs-results-table');
  await expect(results).toBeVisible({ timeout: 300_000 });
  await expect(page.getByText('5 ok')).toBeVisible();
  await expect(page.getByText('506 rows used')).toBeVisible();
  await expect(page.getByText('Fold stability').first()).toBeVisible();

  await page.getByTestId('fs-apply').click();
  await expect(page.getByTestId('fs-apply-new-formula')).toContainText('medv ~');
  await page.getByTestId('fs-apply-confirm-button').click();
  const formula = (await storeState(page)).recipes[0].formula as string;
  expect(formula.startsWith('medv ~ ')).toBeTruthy();
  expect(formula).toContain('lstat');

  // Build & Execute: the linear default plus the two quick-add tree models.
  let jobId = '';
  page.on('response', async (r) => {
    if (r.url().endsWith('/api/workflow/run') && r.request().method() === 'POST') {
      jobId = (await r.json().catch(() => ({}))).job_id ?? jobId;
    }
  });
  await page.goto('/workflow/build');
  await skipTour(page);
  const model = page.locator('#section-model');
  await model.getByRole('button', { name: 'Quick add Random Forest' }).click();
  await model.getByRole('button', { name: 'Quick add Boosted Trees' }).click();
  await expect(page.locator('#section-execute')).toContainText('3 workflows', { timeout: 15_000 });
  await page.getByTestId('start-workflow').click();
  await expect.poll(() => jobId, { timeout: 30_000 }).not.toBe('');
  const done = await waitJob(request, jobId, 240_000);
  expect(done.status).toBe('completed');
  builtBostonJob = jobId;
  const stats = await testStats(request, jobId);
  const rmse = stats.filter((r) => r.metric === 'rmse');
  expect(rmse).toHaveLength(3);
  for (const r of rmse) expect(Number.isFinite(Number(r.value))).toBeTruthy();
});

test('4 API runs: airpassengers TS models, lag recipe and the tuned boston run finished', async ({ request }) => {
  expect(status.airTs.status).toBe('completed');
  const ts = await testStats(request, jobs.airTs);
  const ets = ts.find((r) => r.model_id === 'formula_1_exp_smoothing' && r.metric === 'rmse');
  expect(Number(ets?.value)).toBeGreaterThan(0);
  expect(Number(ets?.value)).toBeLessThan(40); // seasonal ETS tracks the 1958-60 test window
  expect(['completed', 'completed_with_errors']).toContain(status.airLag.status);
  const lag = await testStats(request, jobs.airLag);
  const lm = lag.find((r) => r.model_id === 'recipe_1_linear_reg' && r.metric === 'rmse');
  expect(Number(lm?.value)).toBeLessThan(40);
  expect(status.tuned.status).toBe('completed');
});

test('5 Model Comparison: leaderboard, significance matrix and an averaged ensemble on the boston run', async ({ page }) => {
  test.setTimeout(180_000);
  await openRun(page, builtBostonJob, '/dashboard/comparison');
  await expect(page.getByText('Summary Statistics', { exact: true })).toBeVisible({ timeout: 60_000 });
  for (const id of ['formula_1_linear_reg', 'formula_1_rand_forest', 'formula_1_boost_tree']) {
    await expect(page.getByText(id, { exact: true }).first()).toBeVisible();
  }
  await expect(page.getByText('Pairwise Significance').first()).toBeVisible({ timeout: 30_000 });
  await expect(page.getByText('All pairs').first()).toBeVisible({ timeout: 30_000 });

  await page.getByRole('button', { name: 'Stacking', exact: true }).first().click();
  const ensemble = page.waitForResponse((r) => r.url().includes('/api/stacks/ensemble') && r.request().method() === 'POST', {
    timeout: 120_000,
  });
  await page.getByRole('button', { name: 'Build ensemble' }).click();
  const res = await ensemble;
  expect(res.status(), await res.text()).toBe(200);
});

test('6 Model Details and Explain on the boston run', async ({ page }) => {
  test.setTimeout(180_000);
  await openRun(page, builtBostonJob, '/dashboard/details');
  await expect(page.getByText('Selected Model', { exact: true })).toBeVisible({ timeout: 60_000 });
  await expect(page.getByText('Residual Diagnostics').first()).toBeVisible({ timeout: 30_000 });
  await page.goto('/dashboard/explain');
  await expect(page.getByText('SHAP Feature Importance').first()).toBeVisible({ timeout: 60_000 });
  await expect(page.getByText('lstat').first()).toBeVisible();
});

test('7 Forecast (ETS, 6 steps), What-If on lstat and Optimise', async ({ page }) => {
  test.setTimeout(240_000);
  await openRun(page, jobs.airTs, '/dashboard/forecast');
  const modelSel = page.locator('select').filter({ hasText: 'formula_1_exp_smoothing' }).first();
  await expect(modelSel).toBeVisible({ timeout: 60_000 });
  const etsValue = await modelSel
    .locator('option')
    .evaluateAll((os) => os.find((o) => o.textContent?.startsWith('formula_1_exp_smoothing'))?.getAttribute('value') ?? '');
  await modelSel.selectOption(etsValue);
  await page.locator('#forecast-horizon').fill('6');
  const gen = page.waitForResponse((r) => r.url().endsWith('/api/forecast/generate'), { timeout: 120_000 });
  await page.getByRole('button', { name: 'Generate Forecast' }).click();
  const body = await (await gen).json();
  expect(body.predictions).toHaveLength(6);
  for (const v of body.predictions) expect(Number.isFinite(v)).toBeTruthy();
  await expect(page.getByText('Forecast values: passengers')).toBeVisible();
});

test('7b What-If and Optimise on the boston run', async ({ page }) => {
  test.setTimeout(180_000);
  await openRun(page, builtBostonJob, '/dashboard/whatif');
  const box = page.getByLabel('lstat value');
  await expect(box).toBeVisible({ timeout: 60_000 });
  await box.fill('5');
  await box.press('Enter');
  await expect(page.getByText('No change')).toHaveCount(0, { timeout: 30_000 });

  await page.goto('/dashboard/optimise');
  await page.getByLabel('Include lstat').check({ timeout: 60_000 });
  const opt = page.waitForResponse((r) => r.url().includes('/api/optimize') && r.request().method() === 'POST', {
    timeout: 120_000,
  });
  await page.getByRole('button', { name: 'Run optimisation' }).click();
  const res = await opt;
  expect(res.status(), await res.text()).toBe(200);
});

test('8 Reports: template and HTML export on the boston run', async ({ page }) => {
  test.setTimeout(180_000);
  await openRun(page, builtBostonJob, '/dashboard/reports');
  await expect(page.getByText('Choose a Template', { exact: true })).toBeVisible({ timeout: 60_000 });
  await expect(page.getByRole('button', { name: /export report/i })).toBeEnabled({ timeout: 60_000 });
  const gallery = page.getByText('Choose a Template', { exact: true }).locator('xpath=..');
  await gallery.getByRole('button', { name: /^Model Comparison/ }).click();
  await expect(page.locator('.ipad-tile-grid')).toBeVisible({ timeout: 15_000 });
  const download = page.waitForEvent('download', { timeout: 60_000 }).catch(() => null);
  await page.getByRole('button', { name: /export report/i }).click();
  const html = page.getByRole('menuitem', { name: /html/i }).or(page.getByRole('button', { name: /^html/i }));
  if (await html.first().isVisible({ timeout: 3_000 }).catch(() => false)) await html.first().click();
  const file = await download;
  expect(file, 'an HTML file is downloaded').not.toBeNull();
  expect(file!.suggestedFilename()).toMatch(/\.html?$/);
});

test('9 Experiments: the builder run is listed, can be named, reopened and its settings loaded', async ({ page, request }) => {
  test.setTimeout(180_000);
  await openRun(page, builtBostonJob, '/dashboard/experiments');
  await page.getByTestId('experiments-search').fill(builtBostonJob);
  const row = page.getByTestId('experiments-row').first();
  await expect(row).toBeVisible({ timeout: 60_000 });
  await row.getByRole('button', { name: /^Name run of/ }).click();
  await row.getByRole('textbox').fill('boston audit run');
  await row.getByRole('button', { name: 'Save the name' }).click();
  await expect(row.getByTestId('experiments-name')).toHaveText('boston audit run');
  const stored = await (await request.get(`/api/experiments/runs/${builtBostonJob}`)).json();
  expect(stored.name).toBe('boston audit run');

  await row.getByRole('button', { name: /Load settings of run/ }).click();
  const confirm = page.getByRole('group', { name: "Replace the builder's settings?" }).getByRole('button').first();
  if (await confirm.isVisible({ timeout: 3_000 }).catch(() => false)) await confirm.click();
  await expect
    .poll(async () => ((await storeState(page))?.models ?? []).map((m: { type: string }) => m.type).sort().join(','), {
      timeout: 30_000,
    })
    .toBe('boost_tree,linear_reg,rand_forest');

  await page.goto('/dashboard/experiments');
  await page.getByTestId('experiments-search').fill(builtBostonJob);
  await page.getByTestId('experiments-row').first().getByRole('button', { name: /^Reopen run of/ }).click();
  await expect(page).toHaveURL(/\/dashboard\/comparison/, { timeout: 60_000 });
  await expect(page.getByText('Summary Statistics', { exact: true })).toBeVisible({ timeout: 60_000 });
});

test('10 Tuning tab shows the selected configuration of the tuned boston run', async ({ page }) => {
  test.setTimeout(120_000);
  await openRun(page, jobs.tuned, '/dashboard/tuning');
  await expect(page.getByText('Selected configuration').first()).toBeVisible({ timeout: 60_000 });
  await expect(page.getByText(/mtry/).first()).toBeVisible();
});

// --------------------------------------------------------------- defects

test('DEFECT P4: a bundled example is told apart from same-named uploads in Saved Datasets', async ({ page }) => {
  await freshPage(page);
  await page.goto('/workflow/data');
  await skipTour(page);
  await page.evaluate(() =>
    document.querySelectorAll('details').forEach((d) => {
      if (d.textContent?.includes('Dataset library')) d.open = true;
    }),
  );
  await page.locator('#saved-dataset-search').fill('boston_housing');
  const rows = page.getByTestId('saved-dataset-row');
  await expect(rows.first()).toBeVisible({ timeout: 30_000 });
  const example = page.locator(`[data-testid="saved-dataset-row"][title="file_id: ${BOSTON}"]`);
  await expect(example).toContainText(/example|bundled|sample/i, { timeout: 5_000 });
});

test('DEFECT: Saved Datasets "Load" leaves the builder formula on the "outcome ~ ." placeholder', async ({ page }) => {
  await freshPage(page);
  await loadSaved(page, AIR);
  await page.goto('/workflow/build');
  await skipTour(page);
  await expect(page.locator('#section-execute')).toBeVisible({ timeout: 30_000 });
  const formula = (await storeState(page)).recipes[0].formula as string;
  expect(formula.startsWith('passengers ~')).toBeTruthy();
});

test('DEFECT P3: no univariate steer before Run for "passengers ~ ." with a regression model', async ({ page, request }) => {
  test.fail(EXPECT_DEFECTS, 'validate returns valid with no warnings; the Execute card reads "Ready" and the run fails');
  const res = await request.post('/api/workflow/validate', {
    data: payload({
      fileId: AIR,
      roles: AIR_ROLES,
      formula: 'passengers ~ .',
      models: [{ name: 'Linear Regression', model_type: 'linear_reg', engine: 'sklearn', params: {} }],
    }),
  });
  const body = await res.json();
  expect(body.valid).toBe(true);
  await freshPage(page);
  await loadExampleCard(page, 'airpassengers.csv');
  await page.goto('/workflow/build');
  await skipTour(page);
  const execute = page.locator('#section-execute');
  await expect(execute).toContainText(/Ready|Blocked/, { timeout: 30_000 });
  const warned = [...body.errors, ...body.warnings].some((w: string) => /predictor|univariate|intercept|step_lag/i.test(w));
  const uiWarned = /no predictor|univariate|intercept-only|step_lag|time-series model/i.test(await execute.innerText());
  expect(warned || uiWarned).toBeTruthy();
});

test('DEFECT P2: linear_reg(pymc) with draws/tune/chains fails with an unexplained "No valid models could be created"', async ({ request }) => {
  const done = status.pymcKnobs;
  expect(String(done.error ?? '')).not.toBe('No valid models could be created');
  expect(done.status).toBe('completed');
  void request;
});

test('DEFECT: Explore decomposition detects period 72 for a monthly series (expected 12)', async ({ page }) => {
  test.fail(EXPECT_DEFECTS, '_detect_period in api/routes/data.py takes the FFT peak of the un-detrended series');
  test.setTimeout(150_000);
  await freshPage(page);
  await loadSaved(page, AIR);
  await page.locator('button[data-nav-id="explore"]').first().click();
  await expect(page.getByText('Scatter Plot Explorer').first()).toBeVisible({ timeout: 60_000 });
  await page.getByRole('button', { name: 'Decompose' }).click();
  await expect(page.getByText(/Detected period:/)).toBeVisible({ timeout: 60_000 });
  await expect(page.getByText('Detected period: 12')).toBeVisible({ timeout: 5_000 });
});

test('DEFECT: prophet_reg fails on a lag recipe with step_naomit ("Length of values (103) ... (115)")', async ({ request }) => {
  test.fail(EXPECT_DEFECTS, 'raw-path prophet receives the outcome index before step_naomit drops the 12 lag rows');
  const errors = (await (await request.get(`/api/results/${jobs.airLag}/errors`)).json()) as Array<{ wflow_id: string; error: string }>;
  expect(errors.filter((e) => e.wflow_id.includes('prophet'))).toHaveLength(0);
});

test('DEFECT: auto_arima stores a fitted value of 0 for the first training row', async ({ request }) => {
  const out = await (await request.get(`/api/results/${jobs.airTs}/outputs?limit=2000`)).json();
  const rows = (out.data as Array<Record<string, unknown>>).filter(
    (r) => r.model_id === 'formula_1_arima_reg' && r.split === 'train',
  );
  expect(rows.length).toBeGreaterThan(100);
  expect(rows[0].fitted).not.toBe(0);
});

test('DEFECT: the builder-default ARIMA (d=0, seasonal period 1) forecasts a flat line for a trending seasonal series', async ({ request }) => {
  test.fail(EXPECT_DEFECTS, 'catalogue defaults pin non_seasonal_differences=0 and seasonal_period=1 for the auto_arima engine');
  const res = await request.post('/api/forecast/generate', {
    data: { workflow_id: jobs.airTs, model_id: 'formula_1_arima_reg', horizon: 12, frequency: 'auto' },
  });
  expect(res.ok(), await res.text()).toBeTruthy();
  const preds = (await res.json()).predictions as number[];
  expect(new Set(preds.map((v) => v.toFixed(2))).size).toBeGreaterThan(1);
});

test('DEFECT: Forecast starts at the end of training, inside the observed test window, with no note', async ({ page }) => {
  test.fail(EXPECT_DEFECTS, 'forecast dates begin 1958-08-01 while the panel plots observations to 1960-12');
  test.setTimeout(120_000);
  await openRun(page, jobs.airTs, '/dashboard/forecast');
  await expect(page.getByRole('button', { name: 'Generate Forecast' })).toBeVisible({ timeout: 60_000 });
  const gen = page.waitForResponse((r) => r.url().endsWith('/api/forecast/generate'), { timeout: 120_000 });
  await page.getByRole('button', { name: 'Generate Forecast' }).click();
  const body = await (await gen).json();
  const first = String(body.dates[0]).slice(0, 10);
  const noted = await page
    .getByText(/end of (the )?training|training (data|window) ends|test window/i)
    .first()
    .isVisible()
    .catch(() => false);
  expect(first > '1960-12-01' || noted).toBeTruthy();
});

test('FIXED: Experiments has no data file name for a run built from an Example dataset card', async ({ request }) => {
  const run = await (await request.get(`/api/experiments/runs/${builtBostonJob}`)).json();
  expect(run.data_file_name).toBe('boston_housing.csv');
});

test('DEFECT: cross-sectional boston run is drawn as a time series with MDA and "(by date)" labels', async ({ page }) => {
  test.fail(EXPECT_DEFECTS, 'Compare titles the row-index chart "Model Comparison (Time Series)" for a no-date random split');
  test.setTimeout(120_000);
  await openRun(page, builtBostonJob, '/dashboard/comparison');
  await expect(page.getByText('Summary Statistics', { exact: true })).toBeVisible({ timeout: 60_000 });
  await expect(page.getByText('Model Comparison (Time Series)')).toHaveCount(0, { timeout: 5_000 });
});

test('DEFECT: SHAP refusal reads "a arima_reg model"', async ({ page }) => {
  test.fail(EXPECT_DEFECTS, 'article is hard-coded as "a" in the SHAP empty state');
  test.setTimeout(120_000);
  await openRun(page, jobs.airTs, '/dashboard/explain');
  await expect(page.getByText('SHAP cannot explain this model')).toBeVisible({ timeout: 60_000 });
  await expect(page.getByText(/SHAP cannot explain a arima_reg model/)).toHaveCount(0);
});
