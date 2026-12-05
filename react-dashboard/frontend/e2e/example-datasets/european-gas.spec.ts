import { test, expect, type APIRequestContext, type Page } from '@playwright/test';
import { readFileSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';

const HERE = dirname(fileURLToPath(import.meta.url));

/**
 * Real-use audit of the dashboard on the bundled `example-european_gas_demand`
 * panel: 24 countries x 4018 daily rows (2013-01-01..2024-01-01), outcome
 * `gas_demand`, predictors `temperature` and `wind_speed`, group `country`.
 * The file is stacked country by country (each country's dates in order).
 *
 * EDA and Feature Selection read the full example. Modelling uses Germany,
 * Spain and Sweden from 2021-01-02 (3 x 1095 rows), uploaded with save=false
 * and sorted by date, because the bundled row order cannot be split in time
 * (see the first DEFECT). Two more save=false uploads add a short Luxembourg
 * series (P7): 32 rows after the train/test cut, and 19 rows inside the
 * training window. One more sorts the whole example (24 countries) for a scale
 * check, and one holds Austria with wind_speed in tens of m/s (lasso units test).
 *
 * Runs (real backend, started in beforeAll):
 *   nested3  linear_reg + rand_forest + boost_tree + arima_reg + prophet_reg, nested per
 *            country, recipe `gas_demand ~ .` + step_lag(gas_demand, 1,7) + step_naomit,
 *            80/20 time split
 *   tuned3   tune_grid (2 levels) on boost_tree trees/tree_depth + linear_reg, time_series_cv
 *   full24   nested linear_reg on the date-sorted 24-country file
 *   example  nested linear_reg on the bundled example as stored (expected to fail today)
 *   lateLux  nested linear_reg + arima_reg, Luxembourg only after the cut
 *   skip     nested linear_reg + arima_reg, Luxembourg 19 rows (min_group_size 30)
 *
 * Tests named "DEFECT ..." are marked test.fail(): each asserts the behaviour
 * the dashboard should have, so it fails today and passes once fixed.
 */

const DATASET = 'example-european_gas_demand';
const SUBSET = ['Germany', 'Spain', 'Sweden'];
const ROLES = { target: 'gas_demand', date: 'date', group: 'country', predictors: ['temperature', 'wind_speed'] };

type ModelConfig = { name: string; model_type: string; engine: string; params: Record<string, unknown> };
const LINEAR: ModelConfig = { name: 'Linear Regression', model_type: 'linear_reg', engine: 'sklearn', params: {} };
const FOREST: ModelConfig = { name: 'Random Forest', model_type: 'rand_forest', engine: 'sklearn', params: { trees: 100 } };
const BOOST: ModelConfig = { name: 'XGBoost', model_type: 'boost_tree', engine: 'xgboost', params: { trees: 100 } };
const ARIMA: ModelConfig = { name: 'ARIMA', model_type: 'arima_reg', engine: 'auto_arima', params: {} };
const PROPHET: ModelConfig = { name: 'Prophet', model_type: 'prophet_reg', engine: 'prophet', params: {} };

const LAG_STEPS = [
  { type: 'step_lag', params: { lags: '1,7' }, columns: { columns: ['gas_demand'] } },
  { type: 'step_naomit', params: {}, columns: {} },
];

function runPayload(fileId: string, models: ModelConfig[], extra: Record<string, unknown> = {}) {
  return {
    data_file_id: fileId,
    column_roles: ROLES,
    split_config: { type: 'initial_time_split', prop: 0.8 },
    recipes: [{ name: 'base', formula: 'gas_demand ~ .', steps: LAG_STEPS }],
    models,
    workflow_set: { mode: 'cross', fit_mode: 'nested', per_group_prep: true },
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

async function waitJob(request: APIRequestContext, jobId: string, maxMs: number): Promise<{ status: string; error?: string }> {
  const end = Date.now() + maxMs;
  let body: { status: string; error?: string } = { status: 'pending' };
  while (Date.now() < end) {
    body = await (await request.get(`/api/workflow/status/${jobId}`)).json();
    if (['completed', 'completed_with_errors', 'failed', 'cancelled'].includes(body.status)) break;
    await new Promise((r) => setTimeout(r, 3000));
  }
  return body;
}

type CsvRow = { date: string; temperature: string; wind_speed: string; gas_demand: string; country: string };

function readExample(): { header: string; rows: CsvRow[]; lines: string[] } {
  const csvPath = join(HERE, '..', '..', '..', 'backend', 'sample_data', 'european_gas_demand.csv');
  const lines = readFileSync(csvPath, 'utf8').trim().split('\n');
  const header = lines[0];
  const rows = lines.slice(1).map((l) => {
    const [date, temperature, wind_speed, gas_demand, country] = l.split(',');
    return { date, temperature, wind_speed, gas_demand, country };
  });
  return { header, rows, lines: lines.slice(1) };
}

/** Sort by date, then country (stable), and upload as a session-only file (save=false: no sidecar). */
async function uploadRows(request: APIRequestContext, name: string, header: string, rows: CsvRow[]): Promise<string> {
  const sorted = [...rows].sort((a, b) => (a.date === b.date ? a.country.localeCompare(b.country) : a.date < b.date ? -1 : 1));
  const body = [header, ...sorted.map((r) => [r.date, r.temperature, r.wind_speed, r.gas_demand, r.country].join(','))].join('\n') + '\n';
  const res = await request.post('/api/data/upload?save=false', {
    multipart: { file: { name, mimeType: 'text/csv', buffer: Buffer.from(body) } },
  });
  expect(res.ok(), await res.text()).toBeTruthy();
  const out = await res.json();
  expect(out.rows).toBe(rows.length);
  return out.file_id as string;
}

async function dismissTour(page: Page) {
  const skip = page.getByRole('button', { name: /skip tour/i });
  if (await skip.isVisible({ timeout: 2_000 }).catch(() => false)) await skip.click();
}

/** Fresh storage with the onboarding wizard marked as seen. */
async function seedFresh(page: Page) {
  await page.addInitScript(() => {
    if (sessionStorage.getItem('__eg_seeded')) return;
    sessionStorage.setItem('__eg_seeded', '1');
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
    .toBe('gas_demand');
}

/** Open `urlPath` with `jobId` as the only run in history. */
async function openJob(page: Page, jobId: string, urlPath: string, models: string[]) {
  await page.addInitScript(
    ({ id, mods }) => {
      if (sessionStorage.getItem('__eg_job')) return;
      sessionStorage.setItem('__eg_job', '1');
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
                name: 'European gas',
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

const SHOTS = process.env.EG_SHOTS ?? '';
async function shot(page: Page, name: string) {
  if (SHOTS) await page.screenshot({ path: `${SHOTS}/${name}.png`, fullPage: true });
}

const jobs = { nested3: '', tuned3: '', full24: '', example: '', lateLux: '', skip: '' };
const files = { subset: '', full: '', lateLux: '', earlyLux: '', austriaDms: '' };
const NESTED_MODELS = ['linear_reg', 'rand_forest', 'boost_tree', 'arima_reg', 'prophet_reg'];
const LIN_ID = 'recipe_1_linear_reg | linear_reg';
const FOREST_ID = 'recipe_1_rand_forest | rand_forest';
const PROPHET_ID = 'recipe_1_prophet_reg | prophet_reg';

test.describe.configure({ mode: 'serial' });

test.describe('example-european_gas_demand real-use audit', () => {
  test.use({ viewport: { width: 1440, height: 1000 } });

  test.beforeAll(async ({ request }) => {
    test.setTimeout(600_000);
    const reuseFiles = JSON.parse(process.env.EG_FILES ?? '{}') as Record<string, string>;
    const reuseJobs = JSON.parse(process.env.EG_JOBS ?? '{}') as Record<string, string>;
    const { header, rows } = readExample();
    const sub = rows.filter((r) => SUBSET.includes(r.country) && r.date >= '2021-01-02');
    const lux = rows.filter((r) => r.country === 'Luxembourg');
    files.subset = reuseFiles.subset ?? (await uploadRows(request, 'european_gas_3c_3y.csv', header, sub));
    files.full = reuseFiles.full ?? (await uploadRows(request, 'european_gas_24c_sorted.csv', header, rows));
    files.lateLux =
      reuseFiles.lateLux ??
      (await uploadRows(request, 'european_gas_3c_late_lux.csv', header, [...sub, ...lux.filter((r) => r.date >= '2023-12-01')]));
    files.earlyLux =
      reuseFiles.earlyLux ??
      (await uploadRows(request, 'european_gas_3c_early_lux.csv', header, [
        ...sub,
        ...lux.filter((r) => r.date >= '2021-01-02' && r.date <= '2021-01-20'),
      ]));
    // Austria with wind_speed in tens of m/s: the same information in another unit.
    const austria = rows
      .filter((r) => r.country === 'Austria')
      .map((r) => ({ ...r, wind_speed: String(Number(r.wind_speed) / 10) }));
    files.austriaDms = reuseFiles.austriaDms ?? (await uploadRows(request, 'austria_wind_dams.csv', header, austria));

    const specs: Record<keyof typeof jobs, unknown> = {
      nested3: runPayload(files.subset, [LINEAR, FOREST, BOOST, ARIMA, PROPHET]),
      tuned3: runPayload(
        files.subset,
        [
          {
            ...BOOST,
            params: { trees: { type: 'tune', range: [50, 200] }, tree_depth: { type: 'tune', range: [2, 6] } },
          },
          LINEAR,
        ],
        {
          tuning: { method: 'tune_grid', grid_levels: 2 },
          cv: { type: 'time_series_cv', enabled: true, initial: 1500, assess: 180, skip: 180, slices: 3, cumulative: true },
        },
      ),
      full24: runPayload(files.full, [LINEAR]),
      example: runPayload(DATASET, [LINEAR]),
      lateLux: runPayload(files.lateLux, [LINEAR, ARIMA]),
      skip: runPayload(files.earlyLux, [LINEAR, ARIMA]),
    };
    // skip starts alone, after the others end: nested-fit warnings are caught with
    // warnings.catch_warnings, which is process-global, so an overlapping run can lose them.
    const first: Array<keyof typeof jobs> = ['nested3', 'tuned3', 'full24', 'example', 'lateLux'];
    for (const key of first) jobs[key] = reuseJobs[key] ?? (await startJob(request, specs[key]));
    for (const key of first) {
      const { status } = await waitJob(request, jobs[key], 540_000);
      if (key !== 'example') {
        expect(['completed', 'completed_with_errors'], `${key} run ${jobs[key]} ended ${status}`).toContain(status);
      }
    }
    jobs.skip = reuseJobs.skip ?? (await startJob(request, specs.skip));
    const { status } = await waitJob(request, jobs.skip, 540_000);
    expect(['completed', 'completed_with_errors'], `skip run ended ${status}`).toContain(status);
    console.log('EG_FILES', JSON.stringify(files));
    console.log('EG_JOBS', JSON.stringify(jobs));
  });

  // ---------------------------------------------------------------- 1. Data
  test('Data: the example loads with its saved panel roles and validates per country', async ({ page }) => {
    await loadExample(page);
    const state = await page.evaluate(() => JSON.parse(localStorage.getItem('workflow-storage') ?? '{}').state);
    expect(state.dataConfig.selectedFileId).toBe(DATASET);
    expect(state.dataConfig.dateColumn).toBe('date');
    expect(state.dataConfig.groupColumn).toBe('country');
    await expect(page.getByText(/96,?432 rows/).filter({ visible: true }).first()).toBeVisible({ timeout: 30_000 });
    await shot(page, '01-data');
    const withGroup = await (
      await page.request.get(`/api/data/validate/${DATASET}?target=gas_demand&date=date&group=country`)
    ).json();
    expect(withGroup.overall_status).toBe('pass');
    const noGroup = await (await page.request.get(`/api/data/validate/${DATASET}?target=gas_demand&date=date`)).json();
    expect(noGroup.warnings.map((w: { category: string }) => w.category)).toContain('repeated_dates');
  });

  // ---------------------------------------------------------------- 2. Explore
  test('Explore: 96k rows load, correlation starts on one country, autocorrelation reads one group', async ({ page }) => {
    test.setTimeout(180_000);
    await loadExample(page);
    const t0 = Date.now();
    await page.goto('/exploration');
    await dismissTour(page);
    await expect(page.getByText('Top Correlations', { exact: true })).toBeVisible({ timeout: 120_000 });
    console.log('EXPLORE open ms', Date.now() - t0);
    const rows = page.getByLabel('Correlation rows');
    await expect(rows).toBeVisible();
    await expect(rows).toContainText('Austria');
    expect(await rows.locator('option').count()).toBeGreaterThanOrEqual(24);
    await shot(page, '02-explore');
    const card = page.getByTestId('autocorrelation-card');
    await card.scrollIntoViewIfNeeded();
    await expect(card).toBeVisible({ timeout: 30_000 });
    await expect(page.getByLabel('Autocorrelation group')).toBeVisible();
    await expect(page.getByTestId('autocorrelation-summary')).toBeVisible({ timeout: 30_000 });
    await shot(page, '02-explore-acf');
  });

  // ---------------------------------------------------------------- 3. Feature Selection
  test('Feature Selection: pooled starter set + Boruta with 3 stability folds on 96k rows', async ({ page }) => {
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
    const t0 = Date.now();
    await page.getByTestId('fs-run').click();
    // P6: progress is shown while the run is in flight.
    await expect(page.getByTestId('fs-run-progress')).toBeVisible({ timeout: 30_000 });
    const results = page.getByTestId('fs-results-table');
    await expect(results).toBeVisible({ timeout: 240_000 });
    console.log('FS pooled ms', Date.now() - t0);
    await expect(results.locator('tbody tr').filter({ hasText: /step_/ })).toHaveCount(6);
    await expect(page.getByTestId('fs-consensus-table').locator('tbody tr')).toHaveCount(2);
    await expect(page.getByText(/stacked them in one table/).first()).toBeVisible();
    await shot(page, '03-fs-pooled');
  });

  test('Feature Selection: per country on three countries, cross-group consensus, Apply', async ({ page }) => {
    test.setTimeout(300_000);
    await loadExample(page);
    await page.goto('/feature-selection');
    await dismissTour(page);
    await expect(page.getByRole('heading', { name: 'Feature selection', level: 2 })).toBeVisible({ timeout: 60_000 });
    await page.getByTestId('fs-starter-set').click();
    await page.getByTestId('fs-per-group-toggle').check();
    const picker = page.getByTestId('fs-group-picker');
    await expect(picker).toBeVisible({ timeout: 30_000 });
    await expect(picker.locator('input[type="checkbox"]')).toHaveCount(24);
    await page.getByTestId('fs-per-group-controls').getByRole('button', { name: 'None', exact: true }).click();
    for (const c of SUBSET) await picker.getByLabel(`Group ${c}`, { exact: true }).check();
    await expect(page.getByTestId('fs-task-count')).toContainText('15 tasks', { timeout: 30_000 });
    await page.getByTestId('fs-run').click();
    const matrix = page.getByTestId('fs-group-matrix');
    await expect(matrix).toBeVisible({ timeout: 240_000 });
    for (const c of SUBSET) await expect(matrix.getByRole('columnheader', { name: new RegExp(c) }).first()).toBeVisible();
    await expect(page.getByTestId('fs-cross-group-table').locator('tbody tr')).toHaveCount(2);
    await shot(page, '03-fs-per-group');
    await page.getByTestId('fs-apply').click();
    await expect(page.getByTestId('fs-apply-new-formula')).toContainText('gas_demand ~ ');
    await shot(page, '03-fs-apply');
    await page.getByTestId('fs-apply-confirm-button').click();
    await expect
      .poll(() =>
        page.evaluate(() => JSON.parse(localStorage.getItem('workflow-storage') ?? '{}').state?.recipes?.[0]?.formula),
      )
      .toMatch(/^gas_demand ~ .*temperature/);
  });

  test('DEFECT Feature Selection: lasso selection flips when wind_speed is stated in other units', async ({ request }) => {
    test.setTimeout(120_000);
    test.fail(true, 'StepSelectLasso compares raw coefficients against threshold="mean" with no standardisation');
    const run = async (fileId: string) => {
      const res = await request.post('/api/feature-selection/run', {
        data: { file_id: fileId, outcome: 'gas_demand', date_column: 'date', methods: [{ step: 'step_select_lasso' }] },
        timeout: 120_000,
      });
      expect(res.ok(), await res.text()).toBeTruthy();
      const body = await res.json();
      return (body.results as Row[]).find((r) => r.step === 'step_select_lasso')!;
    };
    // Precondition on the per-country run of the full example: Austria keeps temperature only,
    // although wind_speed's lasso coefficient (236.5) is non-zero.
    const perGroup = await request.post('/api/feature-selection/run', {
      data: {
        file_id: DATASET,
        outcome: 'gas_demand',
        date_column: 'date',
        group_column: 'country',
        per_group: true,
        groups: ['Austria'],
        methods: [{ step: 'step_select_lasso' }],
      },
      timeout: 120_000,
    });
    const austria = (await perGroup.json()).groups[0].results[0] as Row;
    expect(austria.kept).toEqual(['temperature']);
    // Same rows, wind_speed divided by 10: temperature (r = -0.64 with demand) must stay selected.
    const rescaled = await run(files.austriaDms);
    expect(rescaled.kept, JSON.stringify(rescaled.scores)).toContain('temperature');
  });

  // ---------------------------------------------------------------- 4. Build & Execute
  test('Build: the builder opens on the example; pre-run validation passes the nested config', async ({ page, request }) => {
    await loadExample(page);
    await page.goto('/workflow/build');
    await dismissTour(page);
    await expect(page.getByTestId('builder-header')).toBeVisible({ timeout: 30_000 });
    await expect(page.locator('#section-execute')).toBeVisible({ timeout: 30_000 });
    await shot(page, '04-build');
    const validate = await request.post('/api/workflow/validate', {
      data: runPayload(files.subset, [LINEAR, FOREST, BOOST, ARIMA, PROPHET]),
    });
    expect((await validate.json()).valid).toBe(true);
  });

  test('Build: the nested run has one finite test RMSE per model per country', async ({ request }) => {
    const rows = statRows(await (await request.get(`/api/results/${jobs.nested3}/stats`)).json());
    const testRmse = rows.filter((r) => r.metric === 'rmse' && r.split === 'test');
    expect(testRmse).toHaveLength(NESTED_MODELS.length * SUBSET.length);
    for (const r of testRmse) expect(Number.isFinite(Number(r.value)), JSON.stringify(r)).toBeTruthy();
    expect(new Set(testRmse.map((r) => r.group))).toEqual(new Set(SUBSET));
    const full = statRows(await (await request.get(`/api/results/${jobs.full24}/stats`)).json());
    expect(new Set(full.filter((r) => r.split === 'test').map((r) => r.group)).size).toBe(24);
  });

  test('DEFECT Build: the bundled example cannot be split in time, yet pre-run validation passes it', async ({
    request,
  }) => {
    const validate = await (await request.post('/api/workflow/validate', { data: runPayload(DATASET, [LINEAR]) })).json();
    const { status, error } = await waitJob(request, jobs.example, 5_000);
    // Observed: validate {valid: true, warnings: []}; run failed "Date column 'date' is not sorted in ascending order".
    if (status === 'failed') {
      expect(JSON.stringify(validate.warnings ?? []) + JSON.stringify(validate.errors ?? []), String(error)).toMatch(
        /sort/i,
      );
    }
    expect(status, String(error)).toBe('completed');
  });

  test('DEFECT Build: a nested recipe that lags the outcome drops the lags and says nothing', async ({ request }) => {
    const result = await resultOf(request, jobs.nested3);
    const terms = (result.coefficients as Row[])
      .filter((r) => r.group === 'Germany' && r.model_id === LIN_ID)
      .map((r) => String(r.variable));
    // Observed: Intercept, temperature, wind_speed only; test R^2 -0.14.
    expect(terms).toEqual(expect.arrayContaining(['gas_demand_lag_1', 'gas_demand_lag_7']));
  });

  test('DEFECT P7 Build: a country whose rows all fall after the train/test cut vanishes without a word', async ({
    request,
  }) => {
    const rows = statRows(await (await request.get(`/api/results/${jobs.lateLux}/stats`)).json());
    expect(new Set(rows.map((r) => r.group))).toEqual(new Set(SUBSET));
    const result = await resultOf(request, jobs.lateLux);
    const said = JSON.stringify([result.workflow_errors, (result.metadata as Row).warnings]);
    expect(said).toMatch(/Luxembourg/);
  });

  test('Tuning: the tuned nested run reports a finite pooled CV RMSE and opens on Tuning', async ({ page, request }) => {
    test.setTimeout(180_000);
    const rows = statRows(await (await request.get(`/api/results/${jobs.tuned3}/stats`)).json());
    const cv = rows.filter((r) => r.metric === 'rmse' && r.split === 'cv');
    expect(cv.length).toBeGreaterThan(0);
    for (const r of cv) expect(Number.isFinite(Number(r.value))).toBeTruthy();
    const meta = (await resultOf(request, jobs.tuned3)).metadata as { warnings?: string[] };
    expect((meta.warnings ?? []).join(' ')).toMatch(/tuned once on folds pooled across all groups/);
    await openJob(page, jobs.tuned3, '/dashboard/tuning', ['boost_tree', 'linear_reg']);
    await expect(page.getByText('Selected configuration').first()).toBeVisible({ timeout: 90_000 });
    await shot(page, '04-tuning');
  });

  // ---------------------------------------------------------------- 5. Compare
  test('Compare: five models on three countries, all-pairs matrix within one country', async ({ page, request }) => {
    test.setTimeout(180_000);
    await openJob(page, jobs.nested3, '/dashboard/comparison', NESTED_MODELS);
    await expect(page.getByText('Summary Statistics', { exact: true })).toBeVisible({ timeout: 90_000 });
    for (const id of NESTED_MODELS) {
      await expect(page.getByText(new RegExp(`recipe_1_${id}`)).filter({ visible: true }).first()).toBeVisible();
    }
    await expect(page.getByText('Pairwise Significance', { exact: true })).toBeVisible();
    await shot(page, '05-compare');
    expect((await request.get(`/api/results/${jobs.nested3}/diebold-mariano/matrix`)).status()).toBe(422);
    const germany = await request.get(`/api/results/${jobs.nested3}/diebold-mariano/matrix?group=Germany`);
    expect(germany.ok(), await germany.text()).toBeTruthy();
    const body = await germany.json();
    expect(body.pairs).toHaveLength(10);
    for (const p of body.pairs as Row[]) if (p.status === 'tested') expect(Number.isFinite(Number(p.p_value))).toBeTruthy();
    await page.getByRole('button', { name: 'Test all pairs', exact: true }).click();
    await expect(page.getByText(/p-value|adjusted/i).first()).toBeVisible({ timeout: 60_000 });
    await shot(page, '05-compare-matrix');
  });

  test('Compare: one nested ensemble per country beats the weaker members', async ({ page, request }) => {
    test.setTimeout(180_000);
    const res = await request.post('/api/stacks/ensemble', {
      data: {
        workflow_id: jobs.nested3,
        model_ids: ['recipe_1_linear_reg', 'recipe_1_prophet_reg', 'recipe_1_rand_forest'],
        kind: 'nested',
        nested_type: 'average',
      },
    });
    expect(res.ok(), await res.text()).toBeTruthy();
    const acc = (await res.json()).accuracy as Row[];
    for (const c of SUBSET) {
      const ens = acc.find((r) => r.country === c && r.model === 'ensemble')!;
      const lin = acc.find((r) => r.country === c && r.model === 'recipe_1_linear_reg')!;
      expect(Number(ens.rmse)).toBeLessThan(Number(lin.rmse));
    }
    await openJob(page, jobs.nested3, '/dashboard/comparison', NESTED_MODELS);
    await expect(page.getByText('Summary Statistics', { exact: true })).toBeVisible({ timeout: 90_000 });
    await page.getByRole('button', { name: 'Stacking', exact: true }).first().click();
    await expect(page.getByText(/ensemble|stack/i).filter({ visible: true }).nth(1)).toBeVisible({ timeout: 60_000 });
    await shot(page, '05-stacking');
  });

  test('Compare: the 24-country run opens and names every country', async ({ page, request }) => {
    test.setTimeout(180_000);
    const t0 = Date.now();
    await openJob(page, jobs.full24, '/dashboard/comparison', ['linear_reg']);
    await expect(page.getByText('Summary Statistics', { exact: true })).toBeVisible({ timeout: 120_000 });
    console.log('FULL24 compare open ms', Date.now() - t0);
    await shot(page, '05-compare-24');
    const rows = statRows(await (await request.get(`/api/results/${jobs.full24}/stats`)).json());
    const r2 = rows.filter((r) => r.metric === 'r_squared' && r.split === 'test');
    expect(r2).toHaveLength(24);
    for (const r of r2) expect(Number.isFinite(Number(r.value))).toBeTruthy();
  });

  test('Compare: Luxembourg (19 rows) is skipped and named on the run', async ({ page, request }) => {
    test.setTimeout(180_000);
    const rows = statRows(await (await request.get(`/api/results/${jobs.skip}/stats`)).json());
    expect(new Set(rows.filter((r) => r.split === 'test').map((r) => r.group))).toEqual(new Set(SUBSET));
    const errors = (await resultOf(request, jobs.skip)).workflow_errors as Array<{ error: string; kind: string }>;
    const skipped = errors.filter((e) => e.kind === 'warning' && /Luxembourg' has only 19 samples/.test(e.error));
    expect(skipped.length).toBeGreaterThan(0);
    await openJob(page, jobs.skip, '/dashboard/comparison', ['linear_reg', 'arima_reg']);
    await expect(page.getByText('Summary Statistics', { exact: true })).toBeVisible({ timeout: 90_000 });
    await expect(page.getByTestId('run-issues-banner')).toContainText("Group 'Luxembourg' has only 19 samples");
    await shot(page, '05-compare-skip');
  });

  // ---------------------------------------------------------------- 6. Details / Explain
  test('Model Details: residual diagnostics for one country', async ({ page }) => {
    await openJob(page, jobs.nested3, '/dashboard/details', NESTED_MODELS);
    await expect(page.getByText('Selected Model', { exact: true })).toBeVisible({ timeout: 90_000 });
    await expect(page.getByText('Residual Diagnostics', { exact: true })).toBeVisible({ timeout: 30_000 });
    await shot(page, '06-details');
  });

  test('Explain: SHAP status per model, forest SHAP, Relationships and the Story', async ({ page, request }) => {
    test.setTimeout(420_000);
    const status = async (modelId: string) =>
      (
        await (
          await request.post('/api/interpret/shap/status', {
            data: { workflow_id: jobs.nested3, model_id: modelId, group: 'Germany' },
          })
        ).json()
      ).state;
    expect(await status(PROPHET_ID)).toBe('unsupported');
    expect(['computable', 'available']).toContain(await status(FOREST_ID));
    const computed = await computeShap(request, jobs.nested3, FOREST_ID, 'Germany');
    expect(computed.ok(), await computed.text()).toBeTruthy();

    await openJob(page, jobs.nested3, '/dashboard/explain', NESTED_MODELS);
    await expect(page.getByText('Selected Model', { exact: true })).toBeVisible({ timeout: 90_000 });
    const picker = page.getByText('Selected Model', { exact: true }).locator('xpath=..').locator('select').first();
    const forest = (await picker.locator('option').allTextContents()).find((o) => o.includes('rand_forest (Germany)'))!;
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

  test('DEFECT Explain: SHAP computed for Germany explains every country with one model', async ({ request }) => {
    test.setTimeout(420_000);
    const computed = await computeShap(request, jobs.nested3, FOREST_ID, 'Germany');
    expect(computed.ok(), await computed.text()).toBeTruthy();
    // Observed: {"group": null, "n_observations": 100}; rows of Germany, Spain and Sweden.
    expect((await computed.json()).group).toBe('Germany');
    const rows = (await resultOf(request, jobs.nested3)).shap_values as Row[];
    const forest = rows.filter((r) => r.model_id === 'recipe_1_rand_forest');
    expect(new Set(forest.map((r) => r.row_group ?? r.group))).toEqual(new Set(['Germany']));
  });

  // ---------------------------------------------------------------- 7. Forecast / What-If / Optimise
  test('Forecast: a short horizon for the nested run with the hold-last-value scenario', async ({ page, request }) => {
    test.setTimeout(240_000);
    const inputs = await request.post('/api/forecast/inputs', {
      data: { workflow_id: jobs.nested3, horizon: 7, model_id: LIN_ID, group: 'Germany' },
    });
    expect(inputs.ok(), await inputs.text()).toBeTruthy();
    const body = await inputs.json();
    expect(body.predictors).toEqual(['temperature', 'wind_speed']);
    // Germany's own values on its last training day (2023-05-27).
    expect(body.last_values).toEqual({ temperature: 13.3, wind_speed: 10.2 });
    await openJob(page, jobs.nested3, '/dashboard/forecast', NESTED_MODELS);
    const generate = page.getByRole('button', { name: 'Generate Forecast' });
    await expect(generate).toBeVisible({ timeout: 60_000 });
    await generate.click();
    // The model needs future temperature and wind_speed: the panel offers the template and the
    // hold-last-value scenario, and names the training end (2023-05-27) as the origin.
    await expect(page.getByText(/needs future values of 2 predictors/).first()).toBeVisible({ timeout: 60_000 });
    const hold = page.getByLabel('Hold each predictor at its last value').first();
    await hold.waitFor({ state: 'visible', timeout: 30_000 });
    await hold.check();
    await generate.click();
    await expect(page.getByTestId('forecast-result-horizon')).toContainText('steps', { timeout: 120_000 });
    await shot(page, '07-forecast');
  });

  test('DEFECT Forecast: a nested model forecasts from the training cut, inside the observed data', async ({
    request,
  }) => {
    test.fail(true, 'The forecast origin is the end of the training split (2023-05-27), not the last observed date (2024-01-01)');
    const inputs = await request.post('/api/forecast/inputs', {
      data: { workflow_id: jobs.nested3, horizon: 7, model_id: LIN_ID, group: 'Germany' },
    });
    const body = await inputs.json();
    // Observed: group_column null, future_dates from 2023-05-28.
    expect(body.group_column, JSON.stringify(body)).toBe('country');
    expect(body.future_dates[0] > '2024-01-01', JSON.stringify(body.future_dates)).toBeTruthy();
  });

  test('What-If: moving temperature for one country', async ({ page }) => {
    test.setTimeout(180_000);
    await openJob(page, jobs.nested3, '/dashboard/whatif', NESTED_MODELS);
    await expect(page.getByText('What-If Analysis', { exact: true })).toBeVisible({ timeout: 60_000 });
    const box = page.getByLabel('temperature value', { exact: true });
    await expect(box).toBeVisible({ timeout: 60_000 });
    await box.fill('-5');
    await box.press('Enter');
    await expect(page.getByText('vs Baseline').first()).toBeVisible({ timeout: 60_000 });
    await shot(page, '07-whatif');
  });

  test('Optimise: the linear model lags gas_demand, so the search is refused with the reason', async ({ page }) => {
    test.setTimeout(180_000);
    await openJob(page, jobs.nested3, '/dashboard/optimise', NESTED_MODELS);
    const tab = page.getByTestId('optimise-tab');
    await expect(tab).toBeVisible({ timeout: 60_000 });
    const picker = tab.getByLabel('Select model to optimise');
    const linear = (await picker.locator('option').allTextContents()).find((o) => o.includes('linear_reg'))!;
    await picker.selectOption({ label: linear });
    const panel = tab.getByTestId('optimise-panel');
    await panel.getByLabel('Include temperature', { exact: true }).check();
    await panel.getByTestId('optimise-run').click();
    // The recipe lags the outcome, which one baseline row cannot supply: the route refuses and
    // says why instead of returning predict()'s generic failure.
    await expect(panel.getByText(/builds features from the outcome 'gas_demand'/)).toBeVisible({ timeout: 120_000 });
    await expect(panel.getByTestId('optimise-result')).toHaveCount(0);
    await shot(page, '07-optimise');
  });

  // ---------------------------------------------------------------- 8. Reports
  test('Reports: Model Comparison template exports HTML on the nested run', async ({ page }) => {
    test.setTimeout(180_000);
    await openJob(page, jobs.nested3, '/dashboard/reports', NESTED_MODELS);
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
    const res = await request.post('/api/export/dashboard-snapshot', { data: { job_id: jobs.nested3 } });
    expect(res.ok(), await res.text()).toBeTruthy();
    const html = await res.text();
    expect(html).toContain('<html');
    expect(html).toContain('recipe_1_prophet_reg');
  });

  test('DEFECT Reports: the header Export snapshot of a nested run shows one country\'s scores as each model\'s', async ({
    request,
  }) => {
    const res = await request.post('/api/export/dashboard-snapshot', { data: { job_id: jobs.nested3 } });
    expect(res.ok(), await res.text()).toBeTruthy();
    const html = await res.text();
    const rows = statRows(await (await request.get(`/api/results/${jobs.nested3}/stats`)).json());
    const sweden = rows.find((r) => r.group === 'Sweden' && r.model_id === LIN_ID && r.split === 'test' && r.metric === 'rmse')!;
    // Precondition: the snapshot's RMSE bar for linear_reg is Sweden's test RMSE (6366.16 on the audit run).
    expect(html).toContain(String(sweden.value).slice(0, 9));
    for (const c of SUBSET) expect(html, `snapshot names ${c}`).toContain(c);
  });

  test('DEFECT P7: Reports never names the country the run skipped', async ({ page }) => {
    test.fail(true, 'The Reports page does not render RunIssuesBanner or any workflow warning');
    await openJob(page, jobs.skip, '/dashboard/reports', ['linear_reg', 'arima_reg']);
    await expect(page.getByText('Choose a Template', { exact: true })).toBeVisible({ timeout: 60_000 });
    await expect(page.getByText(/Luxembourg/).first()).toBeVisible({ timeout: 15_000 });
  });

  test('DEFECT P7: the header Export snapshot of the skip run says nothing about Luxembourg', async ({ request }) => {
    test.fail(true, 'export_dashboard_snapshot renders outputs/stats only, never workflow_errors warnings');
    const res = await request.post('/api/export/dashboard-snapshot', { data: { job_id: jobs.skip } });
    expect(res.ok(), await res.text()).toBeTruthy();
    expect(await res.text()).toMatch(/Luxembourg/);
  });

  // ---------------------------------------------------------------- 9. Experiments
  test('Experiments: the run is listed, can be named and reopened', async ({ page }) => {
    test.setTimeout(180_000);
    await openJob(page, jobs.nested3, '/dashboard/experiments', NESTED_MODELS);
    const tab = page.getByTestId('experiments-tab');
    await expect(tab).toBeVisible({ timeout: 90_000 });
    const row = tab.locator(`[data-testid="experiments-row"][data-job-id="${jobs.nested3}"]`);
    await expect(row).toBeVisible({ timeout: 60_000 });
    await expect(row).toContainText('prophet_reg');
    await row.getByRole('button', { name: /^(Name|Rename) run of/ }).click();
    await row.getByRole('textbox').fill('european gas audit nested3');
    await row.getByRole('button', { name: 'Save the name' }).click();
    await expect(row.getByTestId('experiments-name')).toHaveText('european gas audit nested3', { timeout: 15_000 });
    await shot(page, '09-experiments');
    await row.getByRole('button', { name: /^Reopen run of/ }).click();
    await expect(page.getByText('Summary Statistics', { exact: true })).toBeVisible({ timeout: 90_000 });
  });
});
