import { test, expect, type APIRequestContext, type Page } from '@playwright/test';

/**
 * Real-use audit of the dashboard on the bundled `example-preem` dataset
 * (57 monthly rows, `target` outcome, 8 crack-spread predictors, `totaltar`
 * 72% zeros). Nothing is uploaded: every run reads the saved example by id.
 *
 * Runs (real backend, started together in beforeAll):
 *   core     linear_reg + rand_forest + boost_tree, `target ~ .`, 80/20 time split
 *   dynamic  linear_reg + dynamic_reg (pymc, draws 200 / tune 200 / 1 chain),
 *            conformal intervals on
 *   tuned    tune_grid (3 levels) on linear_reg penalty/mixture and boost_tree
 *            trees, time_series_cv folds on the training rows
 *
 * Tests named "DEFECT ..." are marked test.fail(): each asserts the behaviour
 * the dashboard should have, so it fails today and passes once fixed.
 */

const DATASET = 'example-preem';
const PREDICTORS = [
  'mean_med_diesel_crack_input1_trade_month_lag2',
  'mean_nwe_hsfo_crack_trade_month_lag1',
  'mean_nwe_lsfo_crack_trade_month',
  'mean_nwe_ulsfo_crack_trade_month_lag3',
  'mean_sing_gasoline_vs_vlsfo_trade_month',
  'mean_sing_vlsfo_crack_trade_month_lag3',
  'new_sweet_sr_margin',
  'totaltar',
];
const ROLES = { target: 'target', date: 'date', predictors: PREDICTORS };

type ModelConfig = { name: string; model_type: string; engine: string; params: Record<string, unknown> };
const LINEAR: ModelConfig = { name: 'Linear Regression', model_type: 'linear_reg', engine: 'sklearn', params: {} };
const FOREST: ModelConfig = { name: 'Random Forest', model_type: 'rand_forest', engine: 'sklearn', params: { trees: 100 } };
const BOOST: ModelConfig = { name: 'XGBoost', model_type: 'boost_tree', engine: 'xgboost', params: { trees: 50 } };
const DYNAMIC: ModelConfig = {
  name: 'Dynamic Regression',
  model_type: 'dynamic_reg',
  engine: 'pymc',
  params: { draws: 200, tune: 200, chains: 1 },
};

function runPayload(models: ModelConfig[], extra: Record<string, unknown> = {}, conformal = false) {
  return {
    data_file_id: DATASET,
    column_roles: ROLES,
    split_config: { type: 'initial_time_split', prop: 0.8 },
    recipes: [{ name: 'base', formula: 'target ~ .', steps: [] }],
    models,
    workflow_set: { mode: 'cross', fit_mode: 'standard', per_group_prep: true },
    tuning: { method: 'none' },
    cv: { type: 'vfold_cv', v: 2, enabled: false },
    metrics: { primary: 'rmse', all: ['rmse', 'mae', 'r_squared'] },
    execution: { n_jobs: 1, generate_shap: false, conformal_intervals: conformal, random_seed: 42 },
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

async function dismissTour(page: Page) {
  const skip = page.getByRole('button', { name: /skip tour/i });
  if (await skip.isVisible({ timeout: 2_000 }).catch(() => false)) await skip.click();
}

/** Fresh storage with the onboarding wizard marked as seen. */
async function seedFresh(page: Page) {
  await page.addInitScript(() => {
    if (sessionStorage.getItem('__preem_seeded')) return;
    sessionStorage.setItem('__preem_seeded', '1');
    localStorage.clear();
    localStorage.setItem(
      'onboarding-storage',
      JSON.stringify({ state: { hasSeenWizard: true, showWizard: false }, version: 0 }),
    );
  });
}

/** Data tab -> Saved Datasets -> Load on the bundled example's own row (by file id). */
async function loadExample(page: Page) {
  await seedFresh(page);
  await page.goto('/workflow/data');
  await dismissTour(page);
  const row = page.locator(`[data-testid="saved-dataset-row"][title="file_id: ${DATASET}"]`);
  await row.scrollIntoViewIfNeeded();
  await row.getByRole('button', { name: /^Load/ }).click();
  await expect(page.getByText('Dataset loaded')).toBeVisible({ timeout: 30_000 });
  await expect
    .poll(() =>
      page.evaluate(() => JSON.parse(localStorage.getItem('workflow-storage') ?? '{}').state?.dataConfig?.outcomeColumn),
    )
    .toBe('target');
}

/** Open `urlPath` with `jobId` as the only run in history. */
async function openJob(page: Page, jobId: string, urlPath: string, models: string[]) {
  await page.addInitScript(
    ({ id, mods }) => {
      if (sessionStorage.getItem('__preem_job')) return;
      sessionStorage.setItem('__preem_job', '1');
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
                name: 'Preem margins',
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

function statRows(body: unknown): Array<Record<string, unknown>> {
  if (Array.isArray(body)) return body;
  const obj = body as Record<string, unknown>;
  return (obj.stats ?? obj.data ?? []) as Array<Record<string, unknown>>;
}

const jobs = { core: '', dynamic: '', tuned: '' };
const CORE_MODELS = ['linear_reg', 'rand_forest', 'boost_tree'];

test.describe.configure({ mode: 'serial' });

test.describe('example-preem real-use audit', () => {
  test.use({ viewport: { width: 1440, height: 1000 } });

  test.beforeAll(async ({ request }) => {
    test.setTimeout(720_000);
    jobs.core = await startJob(request, runPayload([LINEAR, FOREST, BOOST]));
    jobs.dynamic = await startJob(request, runPayload([LINEAR, DYNAMIC], {}, true));
    jobs.tuned = await startJob(
      request,
      runPayload(
        [
          {
            ...LINEAR,
            params: {
              penalty: { type: 'tune', range: [0.001, 1.0], scale: 'log' },
              mixture: { type: 'tune', range: [0.0, 1.0] },
            },
          },
          { ...BOOST, params: { trees: { type: 'tune', range: [50, 200], scale: 'linear' } } },
        ],
        {
          tuning: { method: 'tune_grid', grid_levels: 3 },
          cv: { type: 'time_series_cv', enabled: true, initial: 30, assess: 5, skip: 5, slices: 3, cumulative: true },
        },
      ),
    );
    for (const [name, id] of Object.entries(jobs)) {
      const status = await waitJob(request, id, 660_000);
      expect(['completed', 'completed_with_errors'], `${name} run ${id} ended ${status}`).toContain(status);
    }
  });

  // ---------------------------------------------------------------- 1. Data
  test('Data: the example loads with its saved roles and validation', async ({ page }) => {
    await loadExample(page);
    const state = await page.evaluate(() => JSON.parse(localStorage.getItem('workflow-storage') ?? '{}').state);
    expect(state.dataConfig.dateColumn).toBe('date');
    expect(state.dataConfig.selectedFileId).toBe(DATASET);
    await expect(page.getByText('3.7 KB • 57 rows • 10 cols')).toBeVisible({ timeout: 30_000 });
    await expect(page.getByText('57 rows · 10 columns · no missing values')).toBeVisible({ timeout: 30_000 });
    const validation = await page.request.get(`/api/data/validate/${DATASET}?target=target&date_column=date`);
    expect(validation.ok()).toBeTruthy();
    expect((await validation.json()).file_id).toBe(DATASET);
  });

  test('DEFECT Build: a saved example keeps the placeholder formula and Run is blocked', async ({ page }) => {
    await loadExample(page);
    await page.goto('/workflow/build');
    await dismissTour(page);
    const execute = page.locator('#section-execute');
    await expect(execute).toBeVisible({ timeout: 30_000 });
    await expect(page.locator('#section-recipe')).toContainText('target ~ .', { timeout: 10_000 });
    await expect(execute).not.toContainText("Outcome variable 'outcome' not found", { timeout: 5_000 });
  });

  test('DEFECT Data: zero-inflated totaltar is reported as critical outliers', async ({ request }) => {
    test.fail(true, 'IQR is 0 when 72% of values are 0, so every non-zero value is an "outlier"');
    const res = await request.get(`/api/data/validate/${DATASET}?target=target&date_column=date`);
    const body = await res.json();
    const totaltar = body.warnings.find((w: { column: string }) => w.column === 'totaltar');
    expect(totaltar?.severity, JSON.stringify(totaltar)).not.toBe('critical');
  });

  // ---------------------------------------------------------------- 2. Explore
  test('Explore: correlations and the autocorrelation card read the file', async ({ page }) => {
    await loadExample(page);
    await page.goto('/exploration');
    await dismissTour(page);
    await expect(page.getByText('Top Correlations', { exact: true })).toBeVisible({ timeout: 60_000 });
    // ulsfo lag3 and vlsfo lag3 correlate at 0.94 in the file.
    await expect(page.getByText('0.94', { exact: true }).first()).toBeVisible();
    await expect(page.getByText('Autocorrelation and lead-lag', { exact: true })).toBeVisible();
  });

  test('DEFECT Explore: Data Quality splits a single series by the numeric totaltar', async ({ page }) => {
    test.fail(true, 'qualityGroupColOptions accepts any column with 2-20 unique values, including floats');
    await loadExample(page);
    await page.goto('/exploration');
    await dismissTour(page);
    await expect(page.getByText('Top Correlations', { exact: true })).toBeVisible({ timeout: 60_000 });
    await expect(page.getByText('Group by:')).toHaveCount(0, { timeout: 5_000 });
  });

  // ---------------------------------------------------------------- 3. Feature Selection
  test('Feature Selection: starter set + Boruta + p-value, 3 stability folds, Apply', async ({ page }) => {
    test.setTimeout(240_000);
    await loadExample(page);
    await page.goto('/feature-selection');
    await dismissTour(page);
    await expect(page.getByRole('heading', { name: 'Feature selection', level: 2 })).toBeVisible({ timeout: 60_000 });
    await page.getByTestId('fs-starter-set').click();
    const search = page.getByLabel('Search methods');
    for (const step of ['step_boruta', 'step_pvalue']) {
      await search.fill(step);
      await page.getByLabel(`Select ${step}`).check();
    }
    await search.fill('');
    await page.locator('#fs-stability-folds').selectOption('3');
    await page.getByTestId('fs-run').click();
    const results = page.getByTestId('fs-results-table');
    await expect(results).toBeVisible({ timeout: 180_000 });
    const methodRows = results.locator('tbody tr').filter({ hasText: /step_/ });
    await expect(methodRows).toHaveCount(7);
    await expect(methodRows.filter({ hasText: 'OK' })).toHaveCount(7);
    await expect(page.getByTestId('fs-fallback-badge-step_pvalue')).toBeVisible();
    const consensus = page.getByTestId('fs-consensus-table');
    // 7, not 8: the all-zero lasso and p-value fallbacks cast no vote, so one column that only
    // reached the majority through the lasso's keep-all vote no longer does.
    await expect(consensus.locator('tbody tr')).toHaveCount(7);
    await expect(page.getByTestId('fs-apply')).toContainText('kept by at least 3 of 5 methods');
    await page.getByTestId('fs-apply').click();
    await expect(page.getByTestId('fs-apply-new-formula')).toContainText('target ~ ');
    await page.getByTestId('fs-apply-confirm-button').click();
    await expect
      .poll(() =>
        page.evaluate(() => JSON.parse(localStorage.getItem('workflow-storage') ?? '{}').state?.recipes?.[0]?.formula),
      )
      .toMatch(/^target ~ /);
  });

  test('DEFECT Feature Selection: lasso that zeroes every coefficient still keeps and votes for all', async ({
    request,
  }) => {
    const res = await request.post('/api/feature-selection/run', {
      data: { file_id: DATASET, outcome: 'target', date_column: 'date', methods: [{ step: 'step_select_lasso' }] },
    });
    expect(res.ok(), await res.text()).toBeTruthy();
    const lasso = (await res.json()).results[0];
    const allZero = Object.values(lasso.scores as Record<string, number>).every((v) => v === 0);
    expect(allZero, 'precondition: LassoCV zeroed every coefficient').toBeTruthy();
    // A selector that kept nothing must not cast 8 keep votes.
    expect(lasso.kept_all_fallback || lasso.kept.length === 0, JSON.stringify(lasso.kept)).toBeTruthy();
  });

  // ---------------------------------------------------------------- 5. Compare
  test('Compare: three models with finite test RMSE, pairwise and all-pairs DM tests', async ({ page, request }) => {
    test.setTimeout(180_000);
    const rows = statRows(await (await request.get(`/api/results/${jobs.core}/stats`)).json());
    const testRmse = rows.filter((r) => r.metric === 'rmse' && r.split === 'test');
    expect(testRmse).toHaveLength(3);
    for (const r of testRmse) expect(Number.isFinite(Number(r.value))).toBeTruthy();

    await openJob(page, jobs.core, '/dashboard/comparison', CORE_MODELS);
    await expect(page.getByText('Summary Statistics', { exact: true })).toBeVisible({ timeout: 90_000 });
    for (const id of ['formula_1_linear_reg', 'formula_1_rand_forest', 'formula_1_boost_tree']) {
      await expect(page.getByText(id, { exact: true }).first()).toBeVisible();
    }
    await expect(page.getByText('Pairwise Significance', { exact: true })).toBeVisible();
    await page.getByRole('button', { name: 'Run test', exact: true }).click();
    await expect(page.getByText(/p-value/i).first()).toBeVisible({ timeout: 60_000 });
    await page.getByRole('button', { name: 'Test all pairs', exact: true }).click();
    const matrix = await request.get(`/api/results/${jobs.core}/diebold-mariano/matrix`);
    expect(matrix.ok(), await matrix.text()).toBeTruthy();
    expect(JSON.stringify(await matrix.json())).toContain('formula_1_rand_forest');
  });

  test('Compare: Stacking sub-tab opens on the run', async ({ page }) => {
    await openJob(page, jobs.core, '/dashboard/comparison', CORE_MODELS);
    await expect(page.getByText('Summary Statistics', { exact: true })).toBeVisible({ timeout: 90_000 });
    await page.getByRole('button', { name: 'Stacking', exact: true }).first().click();
    await expect(page.getByText(/ensemble|stack/i).first()).toBeVisible({ timeout: 30_000 });
  });

  // ---------------------------------------------------------------- 6. Details / Explain
  test('Model Details: residual diagnostics for the linear model', async ({ page }) => {
    await openJob(page, jobs.core, '/dashboard/details', CORE_MODELS);
    await expect(page.getByText('Selected Model', { exact: true })).toBeVisible({ timeout: 90_000 });
    await expect(page.getByText('Residual Diagnostics', { exact: true })).toBeVisible({ timeout: 30_000 });
    await expect(page.getByText(/DW=\d\.\d+/).first()).toBeVisible();
  });

  test('Explain: SHAP computes for the forest, PDP draws a curve', async ({ page, request }) => {
    test.setTimeout(240_000);
    const status = await request.post('/api/interpret/shap/status', {
      data: { workflow_id: jobs.core, model_id: 'formula_1_rand_forest | rand_forest' },
    });
    expect(status.ok()).toBeTruthy();
    expect((await status.json()).state).not.toBe('missing');

    await openJob(page, jobs.core, '/dashboard/explain', CORE_MODELS);
    await expect(page.getByText('Selected Model', { exact: true })).toBeVisible({ timeout: 90_000 });
    const picker = page.getByText('Selected Model', { exact: true }).locator('xpath=..').locator('select');
    const forest = (await picker.locator('option').allTextContents()).find((o) => o.includes('rand_forest'))!;
    await picker.selectOption({ label: forest });
    const compute = page.getByRole('button', { name: /Compute SHAP/ });
    await expect(compute).toBeVisible({ timeout: 60_000 });
    await compute.click();
    await expect(page.locator('.js-plotly-plot').first()).toBeVisible({ timeout: 150_000 });

    await page.getByRole('button', { name: 'Relationships', exact: true }).click();
    await page.getByRole('button', { name: 'Generate', exact: true }).click();
    const chart = page.locator('.js-plotly-plot').last();
    await expect(chart).toBeVisible({ timeout: 90_000 });
    const points = await chart.evaluate(
      (gd) => ((gd as HTMLElement & { data?: Array<{ y?: unknown[] }> }).data?.[0]?.y ?? []).length,
    );
    expect(points).toBeGreaterThan(1);
  });

  test('DEFECT dynamic_reg: a run with it keeps no fitted model for any model', async ({ request }) => {
    const status = await request.post('/api/interpret/shap/status', {
      data: { workflow_id: jobs.dynamic, model_id: 'formula_1_linear_reg | linear_reg' },
    });
    const body = await status.json();
    expect(body.state, body.message).not.toBe('missing');
  });

  test('DEFECT dynamic_reg: SHAP and Forecast blame the user for the missing fit', async ({ page }) => {
    test.fail(true, 'Messages say re-run with SHAP / forecasting on; neither helps when the fit cannot be saved');
    await openJob(page, jobs.dynamic, '/dashboard/explain', ['linear_reg', 'dynamic_reg']);
    await expect(page.getByText('Selected Model', { exact: true })).toBeVisible({ timeout: 90_000 });
    await expect(page.getByText('SHAP values cannot be computed for this run')).toBeVisible({ timeout: 30_000 });
    await expect(page.getByText('Run the workflow again with SHAP turned on')).toHaveCount(0);
  });

  test('DEFECT dynamic_reg: conformal intervals are skipped without a word', async ({ request }) => {
    const res = await request.get(`/api/results/${jobs.dynamic}`);
    const result = await res.json();
    const payload = result.results ?? result;
    const models = new Set((payload.conformal_predictions ?? []).map((r: { model_id: string }) => r.model_id));
    expect(models.has('formula_1_linear_reg | linear_reg'), 'linear_reg did get intervals').toBeTruthy();
    const notice = JSON.stringify([payload.workflow_errors, payload.metadata?.warnings]);
    expect(models.has('formula_1_dynamic_reg | dynamic_reg') || /dynamic_reg/.test(notice), notice).toBeTruthy();
  });

  // ---------------------------------------------------------------- 7. Forecast / What-If / Optimise
  test('Forecast: hold-last-value scenario forecasts 12 months', async ({ page }) => {
    test.setTimeout(180_000);
    await openJob(page, jobs.core, '/dashboard/forecast', CORE_MODELS);
    const generate = page.getByRole('button', { name: 'Generate Forecast' });
    await expect(generate).toBeVisible({ timeout: 60_000 });
    await generate.click();
    await expect(page.getByText('This model needs future predictor values').first()).toBeVisible({ timeout: 60_000 });
    await page.getByLabel('Hold each predictor at its last value').first().check();
    await generate.click();
    await expect(page.getByTestId('forecast-result-horizon')).toContainText('12 steps', { timeout: 90_000 });
  });

  test('What-If: moving one driver changes the prediction', async ({ page }) => {
    test.setTimeout(180_000);
    await openJob(page, jobs.core, '/dashboard/whatif', CORE_MODELS);
    await expect(page.getByText('What-If Analysis', { exact: true })).toBeVisible({ timeout: 60_000 });
    const box = page.getByLabel('new_sweet_sr_margin value', { exact: true });
    await expect(box).toBeVisible({ timeout: 60_000 });
    await box.fill('10');
    await box.press('Enter');
    await expect(page.getByText('vs Baseline').first()).toBeVisible({ timeout: 60_000 });
  });

  test('Optimise: one input within bounds on the linear model', async ({ page }) => {
    test.setTimeout(180_000);
    await openJob(page, jobs.core, '/dashboard/optimise', CORE_MODELS);
    const tab = page.getByTestId('optimise-tab');
    await expect(tab).toBeVisible({ timeout: 60_000 });
    const picker = tab.getByLabel('Select model to optimise');
    const linear = (await picker.locator('option').allTextContents()).find((o) => o.includes('linear_reg'))!;
    await picker.selectOption({ label: linear });
    const panel = tab.getByTestId('optimise-panel');
    await panel.getByLabel('Include new_sweet_sr_margin', { exact: true }).check();
    await panel.getByTestId('optimise-run').click();
    await expect(panel.getByTestId('optimise-result')).toBeVisible({ timeout: 120_000 });
    await expect(panel.getByTestId('optimise-best-new_sweet_sr_margin')).toHaveText(/^-?[\d,]+\.\d{3}$/);
  });

  // ---------------------------------------------------------------- 4b. Tuning
  test('Tuning: the tuned run lists a selected configuration per workflow', async ({ page, request }) => {
    const rows = statRows(await (await request.get(`/api/results/${jobs.tuned}/stats`)).json());
    expect(rows.filter((r) => r.metric === 'rmse' && r.split === 'cv')).toHaveLength(2);
    await openJob(page, jobs.tuned, '/dashboard/tuning', ['linear_reg', 'boost_tree']);
    await expect(page.getByText('Selected configuration').first()).toBeVisible({ timeout: 90_000 });
  });

  // ---------------------------------------------------------------- 8. Reports
  test('Reports: Model Comparison template exports HTML', async ({ page }) => {
    test.setTimeout(180_000);
    await openJob(page, jobs.core, '/dashboard/reports', CORE_MODELS);
    await expect(page.getByText('Choose a Template', { exact: true })).toBeVisible({ timeout: 60_000 });
    await expect(page.getByRole('button', { name: /export report/i })).toBeEnabled({ timeout: 60_000 });
    const gallery = page.getByText('Choose a Template', { exact: true }).locator('xpath=..');
    await gallery.getByRole('button', { name: /^Model Comparison/ }).click();
    await expect(page.locator('.ipad-tile-grid')).toBeVisible({ timeout: 15_000 });
    await page.getByRole('button', { name: /export report/i }).click();
    const [download] = await Promise.all([
      page.waitForEvent('download', { timeout: 60_000 }),
      page.getByRole('button', { name: /^HTML/ }).first().click(),
    ]);
    expect(download.suggestedFilename()).toMatch(/\.html$/);
  });

  // ---------------------------------------------------------------- 9. Experiments
  test('Experiments: the run is listed, can be named and reopened', async ({ page }) => {
    test.setTimeout(180_000);
    await openJob(page, jobs.core, '/dashboard/experiments', CORE_MODELS);
    const tab = page.getByTestId('experiments-tab');
    await expect(tab).toBeVisible({ timeout: 90_000 });
    const row = tab.locator(`[data-testid="experiments-row"][data-job-id="${jobs.core}"]`);
    await expect(row).toBeVisible({ timeout: 60_000 });
    await expect(row).toContainText('linear_reg');
    await row.getByRole('button', { name: /^(Name|Rename) run of/ }).click();
    await row.getByRole('textbox').fill('preem audit core');
    await row.getByRole('button', { name: 'Save the name' }).click();
    await expect(row.getByTestId('experiments-name')).toHaveText('preem audit core', { timeout: 15_000 });
    await row.getByRole('button', { name: /^Reopen run of/ }).click();
    await expect(page.getByText('Summary Statistics', { exact: true })).toBeVisible({ timeout: 90_000 });
  });
});
