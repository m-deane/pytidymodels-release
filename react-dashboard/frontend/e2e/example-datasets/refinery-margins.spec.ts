import { test, expect, type APIRequestContext, type Page } from '@playwright/test';

/**
 * Real-use audit of the dashboard on the bundled `example-refinery_margins`
 * panel (10 countries x 192 monthly rows, outcome `refinery_kbd`, 17 crude
 * price / margin predictors shared by every country). Nothing is uploaded:
 * every run reads the saved example by id.
 *
 * Runs (real backend, started together in beforeAll):
 *   nested      linear_reg + rand_forest + boost_tree + arima_reg, one model per
 *               country, recipe `refinery_kbd ~ 7 predictors` + step_lag(refinery_kbd, 1,12)
 *               + step_naomit, 80/20 time split
 *   global      the same recipe, one pooled model (fit_mode global), step_lag without group_by
 *   globalGrp   the same, step_lag(group_by=country)
 *   skip        nested, min_group_size 154 (every country now has 154 training rows, so none is skipped)
 *   tuned       nested, tune_grid on rand_forest min_n, time_series_cv folds
 *
 * Tests named "DEFECT ..." are marked test.fail(): each asserts the behaviour
 * the dashboard should have, so it fails today and passes once fixed.
 */

const DATASET = 'example-refinery_margins';
const COUNTRIES = [
  'Algeria',
  'Denmark',
  'Germany',
  'Italy',
  'Netherlands',
  'Norway',
  'Romania',
  'Russian Federation',
  'Turkey',
  'United Kingdom',
];
const FORMULA_PREDICTORS = [
  'brent',
  'dubai',
  'wti',
  'brent_cracking_nw_europe',
  'urals_cracking_nw_europe',
  'urals_cracking_med',
  'es_sider_cracking_med',
];
const FORMULA = `refinery_kbd ~ ${FORMULA_PREDICTORS.join(' + ')}`;
const ROLES = { target: 'refinery_kbd', date: 'date', group: 'country', predictors: FORMULA_PREDICTORS };

type ModelConfig = { name: string; model_type: string; engine: string; params: Record<string, unknown> };
const LINEAR: ModelConfig = { name: 'Linear Regression', model_type: 'linear_reg', engine: 'sklearn', params: {} };
const FOREST: ModelConfig = { name: 'Random Forest', model_type: 'rand_forest', engine: 'sklearn', params: { trees: 100 } };
const BOOST: ModelConfig = { name: 'XGBoost', model_type: 'boost_tree', engine: 'xgboost', params: { trees: 100 } };
const ARIMA: ModelConfig = { name: 'ARIMA', model_type: 'arima_reg', engine: 'auto_arima', params: {} };

const LAG_STEPS = [
  { type: 'step_lag', params: { lags: '1,12' }, columns: { columns: ['refinery_kbd'] } },
  { type: 'step_naomit', params: {}, columns: {} },
];
const LAG_STEPS_GROUPED = [
  { type: 'step_lag', params: { lags: '1,12', group_by: ['country'] }, columns: { columns: ['refinery_kbd'] } },
  { type: 'step_naomit', params: {}, columns: {} },
];

function runPayload(
  models: ModelConfig[],
  fitMode: 'nested' | 'global',
  steps: unknown[] = LAG_STEPS,
  extra: Record<string, unknown> = {},
  workflowSet: Record<string, unknown> = {},
) {
  return {
    data_file_id: DATASET,
    column_roles: ROLES,
    split_config: { type: 'initial_time_split', prop: 0.8 },
    recipes: [{ name: 'base', formula: FORMULA, steps }],
    models,
    workflow_set: { mode: 'cross', fit_mode: fitMode, per_group_prep: true, ...workflowSet },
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

async function dismissTour(page: Page) {
  const skip = page.getByRole('button', { name: /skip tour/i });
  if (await skip.isVisible({ timeout: 2_000 }).catch(() => false)) await skip.click();
}

/** Fresh storage with the onboarding wizard marked as seen. */
async function seedFresh(page: Page) {
  await page.addInitScript(() => {
    if (sessionStorage.getItem('__refinery_seeded')) return;
    sessionStorage.setItem('__refinery_seeded', '1');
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
    .toBe('refinery_kbd');
}

/** Open `urlPath` with `jobId` as the only run in history. */
async function openJob(page: Page, jobId: string, urlPath: string, models: string[]) {
  await page.addInitScript(
    ({ id, mods }) => {
      if (sessionStorage.getItem('__refinery_job')) return;
      sessionStorage.setItem('__refinery_job', '1');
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
                name: 'Refinery margins',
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

// REFINERY_SHOW_DEFECTS=1 runs the DEFECT tests as plain tests, to read why each one fails.
const EXPECT_DEFECTS = process.env.REFINERY_SHOW_DEFECTS !== '1';

async function resultOf(request: APIRequestContext, jobId: string): Promise<Record<string, unknown>> {
  const body = await (await request.get(`/api/results/${jobId}`)).json();
  return (body.results ?? body) as Record<string, unknown>;
}

function statRows(body: unknown): Row[] {
  if (Array.isArray(body)) return body;
  const obj = body as Record<string, unknown>;
  return (obj.stats ?? obj.data ?? []) as Row[];
}

const SHOTS = process.env.REFINERY_SHOTS ?? '';
async function shot(page: Page, name: string) {
  if (SHOTS) await page.screenshot({ path: `${SHOTS}/${name}.png`, fullPage: true });
}

const jobs = { nested: '', global: '', globalGrp: '', skip: '', tuned: '' };
const NESTED_MODELS = ['linear_reg', 'rand_forest', 'boost_tree', 'arima_reg'];
const LIN_ID = 'recipe_1_linear_reg | linear_reg';
const FOREST_ID = 'recipe_1_rand_forest | rand_forest';

test.describe.configure({ mode: process.env.REFINERY_SHOW_DEFECTS === '1' ? 'default' : 'serial' });

test.describe('example-refinery_margins real-use audit', () => {
  test.use({ viewport: { width: 1440, height: 1000 } });

  test.beforeAll(async ({ request }) => {
    test.setTimeout(600_000);
    const reuse = JSON.parse(process.env.REFINERY_JOBS || '{}') as Record<string, string>;
    const specs: Record<keyof typeof jobs, unknown> = {
      nested: runPayload([LINEAR, FOREST, BOOST, ARIMA], 'nested'),
      global: runPayload([LINEAR, FOREST, BOOST], 'global'),
      globalGrp: runPayload([LINEAR, FOREST, BOOST], 'global', LAG_STEPS_GROUPED),
      skip: runPayload([LINEAR, FOREST], 'nested', LAG_STEPS, {}, { min_group_size: 154 }),
      tuned: runPayload(
        [{ ...FOREST, params: { trees: 100, min_n: { type: 'tune', range: [2, 20] } } }, LINEAR],
        'nested',
        LAG_STEPS,
        {
          tuning: { method: 'tune_grid', grid_levels: 3 },
          cv: { type: 'time_series_cv', enabled: true, initial: 100, assess: 12, skip: 12, slices: 3, cumulative: true },
        },
      ),
    };
    // The skip run goes last and alone: its skip warnings are captured with a process-wide
    // warnings.catch_warnings, which loses them when another run overlaps (see the DEFECT note below).
    const together = (Object.keys(specs) as Array<keyof typeof jobs>).filter((k) => k !== 'skip');
    for (const key of together) jobs[key] = reuse[key] ?? (await startJob(request, specs[key]));
    for (const key of together) {
      const status = await waitJob(request, jobs[key], 480_000);
      expect(['completed', 'completed_with_errors'], `${key} run ${jobs[key]} ended ${status}`).toContain(status);
    }
    jobs.skip = reuse.skip ?? (await startJob(request, specs.skip));
    const skipStatus = await waitJob(request, jobs.skip, 120_000);
    expect(['completed', 'completed_with_errors'], `skip run ${jobs.skip} ended ${skipStatus}`).toContain(skipStatus);
  });

  // ---------------------------------------------------------------- 1. Data
  test('Data: the example loads with its saved panel roles and passes validation', async ({ page }) => {
    await loadExample(page);
    const state = await page.evaluate(() => JSON.parse(localStorage.getItem('workflow-storage') ?? '{}').state);
    expect(state.dataConfig.selectedFileId).toBe(DATASET);
    expect(state.dataConfig.dateColumn).toBe('date');
    expect(state.dataConfig.groupColumn).toBe('country');
    await expect(page.getByText(/1,?920 rows/).filter({ visible: true }).first()).toBeVisible({ timeout: 30_000 });
    await shot(page, '01-data');
    const withGroup = await page.request.get(`/api/data/validate/${DATASET}?target=refinery_kbd&date=date&group=country`);
    expect((await withGroup.json()).overall_status).toBe('pass');
    // Without the group column the repeated dates are flagged.
    const noGroup = await (await page.request.get(`/api/data/validate/${DATASET}?target=refinery_kbd&date=date`)).json();
    expect(noGroup.warnings.map((w: { category: string }) => w.category)).toContain('repeated_dates');
  });

  // ---------------------------------------------------------------- 2. Explore
  test('Explore: correlation starts on one country and the autocorrelation card reads one group', async ({ page }) => {
    await loadExample(page);
    await page.goto('/exploration');
    await dismissTour(page);
    await expect(page.getByText('Top Correlations', { exact: true })).toBeVisible({ timeout: 60_000 });
    const rows = page.getByLabel('Correlation rows');
    await expect(rows).toBeVisible();
    // Starts on the first group of the panel, not the pooled table.
    await expect(rows).toContainText('Algeria');
    const card = page.getByTestId('autocorrelation-card');
    await card.scrollIntoViewIfNeeded();
    await expect(card).toBeVisible({ timeout: 30_000 });
    await expect(page.getByLabel('Autocorrelation group')).toBeVisible();
    await expect(page.getByTestId('autocorrelation-summary')).toBeVisible({ timeout: 30_000 });
    await shot(page, '02-explore');
  });

  // ---------------------------------------------------------------- 3. Feature Selection
  test('Feature Selection: pooled starter set + Boruta with 3 stability folds', async ({ page }) => {
    test.setTimeout(240_000);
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
    await expect(results).toBeVisible({ timeout: 180_000 });
    const methodRows = results.locator('tbody tr').filter({ hasText: /step_/ });
    await expect(methodRows).toHaveCount(6);
    // The lasso zeroes every coefficient on this pooled panel, so it casts no vote: 5 voting methods.
    await expect(page.getByTestId('fs-apply')).toContainText(/Apply \d+ columns \(kept by at least 3 of 5 methods\)/);
    await expect(page.getByTestId('fs-consensus-table').locator('tbody tr').first()).toBeVisible();
    // A pooled run on a panel carries the stacked-groups warning.
    await expect(page.getByText(/stacked them in one table/).first()).toBeVisible();
    await shot(page, '03-fs-pooled');
  });

  test('Feature Selection: per country, cross-group consensus, Apply', async ({ page }) => {
    test.setTimeout(240_000);
    await loadExample(page);
    await page.goto('/feature-selection');
    await dismissTour(page);
    await expect(page.getByRole('heading', { name: 'Feature selection', level: 2 })).toBeVisible({ timeout: 60_000 });
    await page.getByTestId('fs-starter-set').click();
    await page.getByTestId('fs-per-group-toggle').check();
    await expect(page.getByTestId('fs-task-count')).toContainText('50 tasks', { timeout: 30_000 });
    await page.getByTestId('fs-run').click();
    const matrix = page.getByTestId('fs-group-matrix');
    await expect(matrix).toBeVisible({ timeout: 180_000 });
    for (const c of ['Algeria', 'United Kingdom']) {
      await expect(matrix.getByRole('columnheader', { name: new RegExp(c) }).first()).toBeVisible();
    }
    const cross = page.getByTestId('fs-cross-group-table');
    await expect(cross.locator('tbody tr')).toHaveCount(17);
    await expect(page.getByTestId('fs-cross-k')).toHaveValue('5');
    await shot(page, '03-fs-per-group');
    await page.getByTestId('fs-apply').click();
    await expect(page.getByTestId('fs-apply-new-formula')).toContainText('refinery_kbd ~ ');
    await page.getByTestId('fs-apply-confirm-button').click();
    await expect
      .poll(() =>
        page.evaluate(() => JSON.parse(localStorage.getItem('workflow-storage') ?? '{}').state?.recipes?.[0]?.formula),
      )
      .toMatch(/^refinery_kbd ~ /);
  });

  test('FIXED Feature Selection: pooled lasso that zeroes every coefficient keeps and votes for all 17', async ({
    request,
  }) => {
    const res = await request.post('/api/feature-selection/run', {
      data: {
        file_id: DATASET,
        outcome: 'refinery_kbd',
        date_column: 'date',
        group_column: 'country',
        methods: [{ step: 'step_select_lasso' }],
      },
    });
    expect(res.ok(), await res.text()).toBeTruthy();
    const lasso = (await res.json()).results[0];
    const allZero = Object.values(lasso.scores as Record<string, number>).every((v) => v === 0);
    expect(allZero, 'precondition: LassoCV zeroed every coefficient').toBeTruthy();
    expect(lasso.kept_all_fallback || lasso.kept.length === 0, JSON.stringify(lasso.kept)).toBeTruthy();
  });

  // ---------------------------------------------------------------- 4. Build & Execute
  test('Build: the nested run has one test RMSE per model per country, all finite', async ({ request }) => {
    const rows = statRows(await (await request.get(`/api/results/${jobs.nested}/stats`)).json());
    const testRmse = rows.filter((r) => r.metric === 'rmse' && r.split === 'test');
    expect(testRmse).toHaveLength(NESTED_MODELS.length * COUNTRIES.length);
    for (const r of testRmse) expect(Number.isFinite(Number(r.value)), JSON.stringify(r)).toBeTruthy();
    expect(new Set(testRmse.map((r) => r.group))).toEqual(new Set(COUNTRIES));
  });

  test('FIXED Build: nested fits ignore the recipe formula and drop the outcome lags', async ({ request }) => {
    const result = await resultOf(request, jobs.nested);
    const coefs = (result.coefficients as Row[]).filter((r) => r.group === 'Germany' && r.model_id === LIN_ID);
    const terms = coefs.map((r) => String(r.variable)).filter((v) => v !== 'Intercept');
    expect(terms, 'the lag features the recipe asked for').toEqual(
      expect.arrayContaining(['refinery_kbd_lag_1', 'refinery_kbd_lag_12']),
    );
    // The recipe names 7 predictors; the fit must not add the other 10 columns of the file.
    expect(terms, JSON.stringify(terms)).not.toContain('bakken_coking_usmc');
  });

  test('DEFECT Build: a global fit lags the outcome across countries and pre-run validation is silent', async ({
    request,
  }) => {
    test.fail(EXPECT_DEFECTS, 'step_lag without group_by lags the stacked panel; /api/workflow/validate does not warn');
    const rmse = async (id: string) =>
      Number(
        statRows(await (await request.get(`/api/results/${id}/stats`)).json()).find(
          (r) => r.metric === 'rmse' && r.split === 'test' && r.model_id === 'recipe_1_linear_reg',
        )?.value,
      );
    const pooled = await rmse(jobs.global);
    const grouped = await rmse(jobs.globalGrp);
    // Observed: 1497.8 (lags across countries) vs 104.7 (group_by=country).
    expect(pooled / grouped, `pooled-lag RMSE ${pooled} vs grouped-lag ${grouped}`).toBeGreaterThan(5);
    const validate = await request.post('/api/workflow/validate', { data: runPayload([LINEAR], 'global') });
    const body = await validate.json();
    expect(JSON.stringify([body.errors, body.warnings]), 'a lag/group_by warning before Run').toMatch(/group_by|lag/i);
  });

  test('DEFECT Build: a global recipe fit leaves the group out of the model it calls "with country as feature"', async ({
    request,
  }) => {
    test.fail(EXPECT_DEFECTS, 'fit_global adds the group column only to plain formulas, not to recipes with a named formula');
    const result = await resultOf(request, jobs.globalGrp);
    const terms = (result.coefficients as Row[])
      .filter((r) => r.model_id === 'recipe_1_linear_reg')
      .map((r) => String(r.variable));
    expect(terms.some((t) => t.startsWith('country')), JSON.stringify(terms)).toBeTruthy();
  });

  test('FIXED Build: the 80/20 time split cuts 2018-10-01 between train and test across countries', async ({
    request,
  }) => {
    const outputs = (await resultOf(request, jobs.nested)).outputs as Row[];
    const lastTrain = new Map<string, string>();
    for (const r of outputs) {
      if (r.model_id !== LIN_ID || r.split !== 'train') continue;
      const g = String(r.group);
      const d = String(r.date);
      if (!lastTrain.has(g) || d > lastTrain.get(g)!) lastTrain.set(g, d);
    }
    expect(lastTrain.size).toBe(COUNTRIES.length);
    // Observed: 2018-10-01 for six countries, 2018-09-01 for Romania, Russia, Turkey and the UK.
    expect(new Set(lastTrain.values()).size, JSON.stringify(Object.fromEntries(lastTrain))).toBe(1);
  });

  test('Tuning: the tuned nested run reports a pooled CV RMSE and says the values were tuned pooled', async ({
    page,
    request,
  }) => {
    const rows = statRows(await (await request.get(`/api/results/${jobs.tuned}/stats`)).json());
    const cv = rows.filter((r) => r.metric === 'rmse' && r.split === 'cv');
    expect(cv.length).toBeGreaterThan(0);
    for (const r of cv) expect(Number.isFinite(Number(r.value))).toBeTruthy();
    const meta = (await resultOf(request, jobs.tuned)).metadata as { warnings?: string[] };
    expect((meta.warnings ?? []).join(' ')).toMatch(/tuned once on folds pooled across all groups/);
    await openJob(page, jobs.tuned, '/dashboard/tuning', ['rand_forest', 'linear_reg']);
    await expect(page.getByText('Selected configuration').first()).toBeVisible({ timeout: 90_000 });
    await shot(page, '04-tuning');
  });

  // ---------------------------------------------------------------- 5. Compare
  test('Compare: four models, the run is per group, pair test and all-pairs matrix within one country', async ({
    page,
    request,
  }) => {
    test.setTimeout(180_000);
    await openJob(page, jobs.nested, '/dashboard/comparison', NESTED_MODELS);
    await expect(page.getByText('Summary Statistics', { exact: true })).toBeVisible({ timeout: 90_000 });
    await shot(page, '05-compare');
    const podium = page.getByText('1st', { exact: true }).first();
    if (await podium.count()) {
      await podium.scrollIntoViewIfNeeded();
      await page.screenshot({ path: SHOTS ? `${SHOTS}/05-podium.png` : undefined });
    }
    for (const id of ['linear_reg', 'rand_forest', 'boost_tree', 'arima_reg']) {
      await expect(page.getByText(new RegExp(id)).filter({ visible: true }).first()).toBeVisible();
    }
    await expect(page.getByText('Pairwise Significance', { exact: true })).toBeVisible();
    // The matrix refuses to pool countries and works within one.
    const pooled = await request.get(`/api/results/${jobs.nested}/diebold-mariano/matrix`);
    expect(pooled.status()).toBe(422);
    const germany = await request.get(`/api/results/${jobs.nested}/diebold-mariano/matrix?group=Germany`);
    expect(germany.ok(), await germany.text()).toBeTruthy();
    const pairs = (await germany.json()).pairs as Array<{ status: string; p_value: number | null }>;
    expect(pairs).toHaveLength(6);
    expect(pairs.filter((p) => p.status === 'tested').every((p) => Number.isFinite(p.p_value))).toBeTruthy();
    await page.getByRole('button', { name: 'Test all pairs', exact: true }).click();
    await expect(page.getByText(/p-value|adjusted/i).first()).toBeVisible({ timeout: 60_000 });
    await shot(page, '05-compare-matrix');
  });

  test('DEFECT P7 Compare: the podium ranks 40 model-country rows together and names no country', async ({ page }) => {
    test.fail(EXPECT_DEFECTS, 'All three podium places are Denmark rows (the smallest refinery); the cards hide the group');
    await openJob(page, jobs.nested, '/dashboard/comparison', NESTED_MODELS);
    await expect(page.getByText('Summary Statistics', { exact: true })).toBeVisible({ timeout: 90_000 });
    const first = page.getByText('1st', { exact: true }).first().locator('xpath=ancestor::div[contains(@class,"rounded")][1]');
    await expect(first).toContainText('rand_forest', { timeout: 30_000 });
    // Observed text: "1st rand_forest recipe_1_rand_forest lowest RMSE 0.034 Rank score (test rows)".
    await expect(first).toContainText('Denmark', { timeout: 5_000 });
  });

  test('Compare: Stacking sub-tab opens on the nested run', async ({ page }) => {
    await openJob(page, jobs.nested, '/dashboard/comparison', NESTED_MODELS);
    await expect(page.getByText('Summary Statistics', { exact: true })).toBeVisible({ timeout: 90_000 });
    await page.getByRole('button', { name: 'Stacking', exact: true }).first().click();
    await expect(page.getByText(/ensemble|stack/i).first()).toBeVisible({ timeout: 30_000 });
    await shot(page, '05-stacking');
  });

  test('Stacking: a nested ensemble weights the members within each country', async ({ request }) => {
    test.setTimeout(240_000);
    const res = await request.post('/api/stacks/ensemble', {
      data: { workflow_id: jobs.nested, model_ids: ['recipe_1_linear_reg', 'recipe_1_rand_forest'], kind: 'nested' },
      timeout: 200_000,
    });
    expect(res.ok(), await res.text()).toBeTruthy();
    const weights = (await res.json()).weights as Array<{ country: string; weight: number }>;
    expect(new Set(weights.map((w) => w.country))).toEqual(new Set(COUNTRIES));
  });

  test('FIXED Stacking: a simple ensemble on a nested run scores the first country\'s fits on every country', async ({
    request,
  }) => {
    test.setTimeout(240_000);
    const res = await request.post('/api/stacks/ensemble', {
      data: { workflow_id: jobs.nested, model_ids: ['recipe_1_linear_reg', 'recipe_1_rand_forest'], kind: 'simple' },
      timeout: 200_000,
    });
    // Either refused, or scored per country: observed 200 with member RMSE ~1,730 and 16% coverage of a 95% interval.
    if (!res.ok()) return;
    const body = await res.json();
    const linear = (body.member_metrics as Array<{ model: string; rmse: number }>).find((m) => m.model === 'recipe_1_linear_reg')!;
    expect(linear.rmse, JSON.stringify(body.member_metrics)).toBeLessThan(500);
    expect(body.interval.coverage).toBeGreaterThan(0.8);
  });

  // ---------------------------------------------------------------- 6. Details / Explain
  test('Model Details: residual diagnostics for one country', async ({ page }) => {
    await openJob(page, jobs.nested, '/dashboard/details', NESTED_MODELS);
    await expect(page.getByText('Selected Model', { exact: true })).toBeVisible({ timeout: 90_000 });
    await expect(page.getByText('Residual Diagnostics', { exact: true })).toBeVisible({ timeout: 30_000 });
    await shot(page, '06-details');
  });

  test('Explain: SHAP computes for the forest in Germany, then Relationships draws a curve', async ({ page, request }) => {
    test.setTimeout(240_000);
    const status = await request.post('/api/interpret/shap/status', {
      data: { workflow_id: jobs.nested, model_id: FOREST_ID, group: 'Germany' },
    });
    expect(status.ok(), await status.text()).toBeTruthy();
    expect(['computable', 'ready']).toContain((await status.json()).state);

    await openJob(page, jobs.nested, '/dashboard/explain', NESTED_MODELS);
    await expect(page.getByText('Selected Model', { exact: true })).toBeVisible({ timeout: 90_000 });
    const picker = page.getByText('Selected Model', { exact: true }).locator('xpath=..').locator('select').first();
    const options = await picker.locator('option').allTextContents();
    // Ten countries x four models, one entry each.
    expect(options.filter((o) => o.includes('rand_forest'))).toHaveLength(COUNTRIES.length);
    const forest = options.find((o) => o.includes('rand_forest') && o.includes('Germany'))!;
    await picker.selectOption({ label: forest });
    const compute = page.getByRole('button', { name: /Compute SHAP/ });
    const plot = page.locator('.js-plotly-plot').first();
    await expect(compute.or(plot).first()).toBeVisible({ timeout: 60_000 });
    if (await compute.isVisible()) await compute.click();
    await expect(plot).toBeVisible({ timeout: 150_000 });
    await shot(page, '06-shap');

    await page.getByRole('button', { name: 'Relationships', exact: true }).click();
    await page.getByRole('button', { name: 'Generate', exact: true }).click();
    const chart = page.locator('.js-plotly-plot').last();
    await expect(chart).toBeVisible({ timeout: 90_000 });
    const points = await chart.evaluate(
      (gd) => ((gd as HTMLElement & { data?: Array<{ y?: unknown[] }> }).data?.[0]?.y ?? []).length,
    );
    expect(points).toBeGreaterThan(1);
    await shot(page, '06-relationships');
  });

  test('FIXED Explain: on-demand SHAP for a nested run explains the first country\'s model on every country', async ({
    request,
  }) => {
    const compute = await request.post('/api/interpret/shap/compute', {
      data: { workflow_id: jobs.nested, model_id: FOREST_ID, group: 'Germany' },
    });
    expect([200, 409]).toContain(compute.status());
    const rows = (await resultOf(request, jobs.nested)).shap_values as Row[];
    const forest = rows.filter((r) => String(r.model_id).startsWith('recipe_1_rand_forest'));
    expect(forest.length).toBeGreaterThan(0);
    const germany = forest.filter((r) => r.row_group === 'Germany' || r.group === 'Germany');
    expect(germany.length).toBeGreaterThan(0);
    const mean = germany.reduce((a, r) => a + Number(r.prediction), 0) / germany.length;
    // Germany runs at 1,500-2,400 kbd; observed predictions are ~510 (Algeria's model, base value 497).
    expect(mean, `mean Germany SHAP prediction ${mean}`).toBeGreaterThan(1200);
  });

  // ---------------------------------------------------------------- 7. Forecast / What-If / Optimise / Reconcile
  test('Forecast: hold-last-value scenario for one country', async ({ page }) => {
    test.setTimeout(180_000);
    await openJob(page, jobs.nested, '/dashboard/forecast', NESTED_MODELS);
    const generate = page.getByRole('button', { name: 'Generate Forecast' });
    await expect(generate).toBeVisible({ timeout: 60_000 });
    await generate.click();
    // The panel says the forecast starts after the training cut (2018-10-01), not after the file's last date.
    await expect(page.getByText(/data this model was fitted on ends at 2018-10-01/).first()).toBeVisible({
      timeout: 60_000,
    });
    const hold = page.getByLabel('Hold each predictor at its last value').first();
    await hold.check();
    await generate.click();
    await expect(page.getByTestId('forecast-result-horizon')).toContainText('12 steps', { timeout: 90_000 });
    await shot(page, '07-forecast');
  });

  test('DEFECT Forecast: a nested model forecasts from the training cut, inside the observed data', async ({
    request,
  }) => {
    test.fail(EXPECT_DEFECTS, 'The forecast origin is the end of the training split (2018-10), not the last observed date (2021-12)');
    const inputs = await request.post('/api/forecast/inputs', {
      data: { workflow_id: jobs.nested, horizon: 3, model_id: LIN_ID, group: 'Germany' },
    });
    expect(inputs.ok(), await inputs.text()).toBeTruthy();
    const body = await inputs.json();
    // The future rows of a per-country fit carry the country.
    expect(body.group_column, JSON.stringify(body)).toBe('country');
    expect(body.future_dates[0] > '2021-12-01', JSON.stringify(body.future_dates)).toBeTruthy();
  });

  test('What-If: moving one driver for one country changes the prediction', async ({ page }) => {
    test.setTimeout(180_000);
    await openJob(page, jobs.nested, '/dashboard/whatif', NESTED_MODELS);
    await expect(page.getByText('What-If Analysis', { exact: true })).toBeVisible({ timeout: 60_000 });
    const box = page.getByLabel('brent value', { exact: true });
    await expect(box).toBeVisible({ timeout: 60_000 });
    await box.fill('120');
    await box.press('Enter');
    await expect(page.getByText('vs Baseline').first()).toBeVisible({ timeout: 60_000 });
    await shot(page, '07-whatif');
  });

  test('DEFECT What-If: the default "All groups (pooled)" on a nested run is the first country\'s model', async ({
    page,
    request,
  }) => {
    test.fail(EXPECT_DEFECTS, 'A nested run has no pooled model; the bare wflow_id holds the first group fit (Algeria)');
    await openJob(page, jobs.nested, '/dashboard/whatif', NESTED_MODELS);
    await expect(page.getByText('What-If Analysis', { exact: true })).toBeVisible({ timeout: 60_000 });
    const features = await (
      await request.get(`/api/whatif/features/${jobs.nested}?model_id=recipe_1_linear_reg`)
    ).json();
    const values: Record<string, unknown> = {};
    for (const f of features.features as Array<{ name: string; mean?: number }>) values[f.name] = f.mean ?? null;
    const predict = async (groupVal: string | null, country: string | null) =>
      (
        await (
          await request.post('/api/whatif/predict', {
            data: {
              workflow_id: jobs.nested,
              model_id: 'recipe_1_linear_reg',
              group_val: groupVal,
              features: { ...values, country },
              include_intervals: false,
            },
          })
        ).json()
      ).prediction as number;
    const algeria = await predict('Algeria', 'Algeria');
    const germanyPooled = await predict(null, 'Germany');
    // Observed: both 496.24. A pooled view that answers with Algeria's model must not exist on a nested run.
    await expect(page.getByText('All groups (pooled)').first()).toHaveCount(0, { timeout: 5_000 });
    expect(germanyPooled, `pooled Germany ${germanyPooled} vs Algeria ${algeria}`).not.toBeCloseTo(algeria, 3);
  });

  test('DEFECT Reconcile: the hierarchy starts on a "group" column this run does not have', async ({ page }) => {
    test.fail(EXPECT_DEFECTS, 'Group columns defaults to the literal "group"; the run grouped by "country"');
    await openJob(page, jobs.nested, '/dashboard/reconcile', NESTED_MODELS);
    await expect(page.getByTestId('reconcile-layout')).toBeVisible({ timeout: 60_000 });
    await expect(page.getByTestId('reconcile-fields').getByRole('textbox').first()).toHaveValue('country', {
      timeout: 10_000,
    });
  });

  test('Optimise: the lag recipe is refused with the reason', async ({ page }) => {
    test.setTimeout(180_000);
    await openJob(page, jobs.nested, '/dashboard/optimise', NESTED_MODELS);
    const tab = page.getByTestId('optimise-tab');
    await expect(tab).toBeVisible({ timeout: 60_000 });
    const picker = tab.getByLabel('Select model to optimise');
    const linear = (await picker.locator('option').allTextContents()).find((o) => o.includes('linear_reg'))!;
    await picker.selectOption({ label: linear });
    const panel = tab.getByTestId('optimise-panel');
    await panel.getByLabel('Include brent', { exact: true }).check();
    await panel.getByTestId('optimise-run').click();
    // The recipe lags refinery_kbd, which one baseline row cannot supply, so the route refuses and says why.
    await expect(panel).toContainText(/builds features from the outcome 'refinery_kbd'/, { timeout: 120_000 });
    await expect(panel.getByTestId('optimise-result')).toHaveCount(0);
    await shot(page, '07-optimise');
  });

  test('Reconcile: bottom-up over the ten countries is coherent', async ({ page, request }) => {
    const res = await request.post('/api/reconcile/reconcile', {
      data: { workflow_id: jobs.nested, hierarchy_spec: { group_columns: ['country'] }, method: 'bottom_up', model_id: LIN_ID },
    });
    expect(res.ok(), await res.text()).toBeTruthy();
    const body = await res.json();
    expect(body.is_coherent).toBe(true);
    expect((body.reconciled_forecasts.Total as number[]).every((v) => Number.isFinite(v))).toBeTruthy();
    await openJob(page, jobs.nested, '/dashboard/reconcile', NESTED_MODELS);
    await expect(page.getByTestId('reconcile-layout')).toBeVisible({ timeout: 60_000 });
    await shot(page, '07-reconcile');
  });

  // ---------------------------------------------------------------- 8. Reports
  test('Reports: Model Comparison template exports HTML on the nested run', async ({ page }) => {
    test.setTimeout(180_000);
    await openJob(page, jobs.nested, '/dashboard/reports', NESTED_MODELS);
    await expect(page.getByText('Choose a Template', { exact: true })).toBeVisible({ timeout: 60_000 });
    await expect(page.getByRole('button', { name: /export report/i })).toBeEnabled({ timeout: 60_000 });
    const gallery = page.getByText('Choose a Template', { exact: true }).locator('xpath=..');
    await gallery.getByRole('button', { name: /^Model Comparison/ }).click();
    await expect(page.locator('.ipad-tile-grid')).toBeVisible({ timeout: 15_000 });
    await shot(page, '08-reports');
    await page.getByRole('button', { name: /export report/i }).click();
    const [download] = await Promise.all([
      page.waitForEvent('download', { timeout: 60_000 }),
      page.getByRole('button', { name: /^HTML/ }).first().click(),
    ]);
    expect(download.suggestedFilename()).toMatch(/\.html$/);
  });

  test('Compare: with min_group_size 154 no country is skipped, because each has 154 training rows', async ({
    page,
    request,
  }) => {
    // The time split cuts every country on 2018-10-01, so each has exactly 154 training rows,
    // which meets min_group_size 154. (The old row-count cut gave four countries 153 rows and
    // skipped them.) No country is skipped, so the run carries no skip or fallback notice.
    const errors = (await resultOf(request, jobs.skip)).workflow_errors as Array<{ error: string; kind: string }>;
    expect(errors.filter((e) => /Skipping this group|below min_group_size/.test(e.error))).toHaveLength(0);
    await openJob(page, jobs.skip, '/dashboard/comparison', ['linear_reg', 'rand_forest']);
    await expect(page.getByText('Summary Statistics', { exact: true })).toBeVisible({ timeout: 90_000 });
  });

  test('P7: the min_group_size run fits all ten countries', async ({ request }) => {
    const stats = statRows(await (await request.get(`/api/results/${jobs.skip}/stats`)).json());
    const fitted = new Set(stats.map((r) => r.group).filter(Boolean));
    expect(fitted.size).toBe(10);
  });

  test('FIXED P7: each skipped-group warning is stored twice', async ({ request }) => {
    const errors = (await resultOf(request, jobs.skip)).workflow_errors as Array<{ error: string; kind: string }>;
    const texts = errors.filter((e) => e.kind === 'warning').map((e) => e.error);
    expect(texts.length, JSON.stringify(texts)).toBe(new Set(texts).size);
  });

  // ---------------------------------------------------------------- 9. Experiments
  test('Experiments: the run is listed, can be named and reopened', async ({ page }) => {
    test.setTimeout(180_000);
    await openJob(page, jobs.nested, '/dashboard/experiments', NESTED_MODELS);
    const tab = page.getByTestId('experiments-tab');
    await expect(tab).toBeVisible({ timeout: 90_000 });
    const row = tab.locator(`[data-testid="experiments-row"][data-job-id="${jobs.nested}"]`);
    await expect(row).toBeVisible({ timeout: 60_000 });
    await expect(row).toContainText('arima_reg');
    await row.getByRole('button', { name: /^(Name|Rename) run of/ }).click();
    await row.getByRole('textbox').fill('refinery audit nested');
    await row.getByRole('button', { name: 'Save the name' }).click();
    await expect(row.getByTestId('experiments-name')).toHaveText('refinery audit nested', { timeout: 15_000 });
    await shot(page, '09-experiments');
    // Submitted through the API, so the run has no builder snapshot: Load settings restores its dataset.
    await row.getByRole('button', { name: /^Load settings of run of/ }).click();
    await row.getByRole('button', { name: 'Replace', exact: true }).click();
    await expect
      .poll(() =>
        page.evaluate(() => JSON.parse(localStorage.getItem('workflow-storage') ?? '{}').state?.dataConfig?.selectedFileId),
      )
      .toBe(DATASET);
    await page.goto('/dashboard/experiments');
    await expect(row).toBeVisible({ timeout: 60_000 });
    await row.getByRole('button', { name: /^Reopen run of/ }).click();
    await expect(page.getByText('Summary Statistics', { exact: true })).toBeVisible({ timeout: 90_000 });
  });
});
