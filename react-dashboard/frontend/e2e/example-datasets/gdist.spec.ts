import { test, expect, type APIRequestContext, type Page } from '@playwright/test';
import { readFileSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';

const HERE = dirname(fileURLToPath(import.meta.url));

/**
 * Real-use audit of the dashboard on the bundled GDIST synthetic panel.
 *
 * - `example-gdist_fvm`: 2 plants (GOE_MED, GOE_NW) x 1461 daily rows, outcome
 *   `target_gasoil_spread_m2m3`, 20 predictors. The generator
 *   (`_md/__data/generate_gdist_fvm_synthetic.py`) builds the outcome from 9 of
 *   them: diesel_crack, brent, crude_inventory_days, refinery_utilization,
 *   seasonal_factor, winter_indicator, product_inventory_days, demand_index,
 *   supply_index. The other 11 are noise.
 * - `example-gdist_fvm_vintage`: the same panel with three revisions per
 *   observation date (`as_of_date` = date, +30 and +60 days), 8766 rows.
 *
 * Runs (real backend, started in beforeAll):
 *   core     nested per plant: linear_reg + rand_forest + boost_tree + arima_reg
 *            (auto_arima), `target ~ .`, 80/20 time split, on example-gdist_fvm
 *   tuned    nested per plant: tune_grid on rand_forest min_n and linear_reg
 *            penalty/mixture, time_series_cv folds on the training rows
 *   asofNw   GOE_NW revisions (session-only upload, save=false, sorted by date),
 *            as-of 2023-12-31 snapshot, linear_reg + rand_forest; the Backtest
 *            tab then runs VintageCV on it
 *   revs     the vintage panel sorted by date (session-only upload), nested,
 *            no as-of snapshot: shows what a user who leaves the As-of card
 *            empty gets (P8)
 *
 * Tests named "DEFECT ..." are marked test.fail(): each asserts the behaviour
 * the dashboard should have, so it fails today and passes once fixed.
 */

const DATASET = 'example-gdist_fvm';
const VINTAGE = 'example-gdist_fvm_vintage';
const TARGET = 'target_gasoil_spread_m2m3';
const PREDICTORS = [
  'brent', 'wti', 'dubai', 'gasoline_crack', 'diesel_crack', 'jet_crack', 'crude_inventory_days',
  'product_inventory_days', 'refinery_utilization', 'demand_index', 'supply_index', 'seasonal_factor',
  'winter_indicator', 'temperature', 'economic_growth', 'industrial_production', 'shipping_cost',
  'port_congestion', 'volatility_index', 'speculation_ratio',
];
const TRUE_DRIVERS = [
  'diesel_crack', 'brent', 'crude_inventory_days', 'refinery_utilization', 'seasonal_factor',
  'winter_indicator', 'product_inventory_days', 'demand_index', 'supply_index',
];
const NOISE = PREDICTORS.filter((p) => !TRUE_DRIVERS.includes(p));
const GROUPS = ['GOE_MED', 'GOE_NW'];
const AS_OF = { vintage_column: 'as_of_date', as_of_date: '2023-12-31', selection: 'latest' as const };

type ModelConfig = { name: string; model_type: string; engine: string; params: Record<string, unknown> };
const LINEAR: ModelConfig = { name: 'Linear Regression', model_type: 'linear_reg', engine: 'sklearn', params: {} };
const FOREST: ModelConfig = { name: 'Random Forest', model_type: 'rand_forest', engine: 'sklearn', params: { trees: 100 } };
const BOOST: ModelConfig = { name: 'XGBoost', model_type: 'boost_tree', engine: 'xgboost', params: { trees: 100 } };
const ARIMA: ModelConfig = { name: 'ARIMA', model_type: 'arima_reg', engine: 'auto_arima', params: {} };

const LIN_ID = 'formula_1_linear_reg | linear_reg';
const FOREST_ID = 'formula_1_rand_forest | rand_forest';
const ARIMA_ID = 'formula_1_arima_reg | arima_reg';
const CORE_MODELS = ['linear_reg', 'rand_forest', 'boost_tree', 'arima_reg'];

type Row = Record<string, unknown>;

function runPayload(
  fileId: string,
  models: ModelConfig[],
  opts: { fitMode?: 'nested' | 'standard'; group?: boolean; extra?: Record<string, unknown> } = {},
) {
  const group = opts.group ?? true;
  return {
    data_file_id: fileId,
    column_roles: {
      target: TARGET,
      date: 'date',
      ...(group ? { group: 'group' } : {}),
      predictors: PREDICTORS,
      exclude: ['as_of_date'],
    },
    split_config: { type: 'initial_time_split', prop: 0.8 },
    recipes: [{ name: 'base', formula: `${TARGET} ~ .`, steps: [] }],
    models,
    workflow_set: { mode: 'cross', fit_mode: opts.fitMode ?? 'nested', per_group_prep: true },
    tuning: { method: 'none' },
    cv: { type: 'vfold_cv', v: 2, enabled: false },
    metrics: { primary: 'rmse', all: ['rmse', 'mae', 'r_squared'] },
    execution: { n_jobs: 1, generate_shap: false, random_seed: 42 },
    ...(opts.extra ?? {}),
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

async function waitJob(request: APIRequestContext, jobId: string, maxMs: number): Promise<{ status: string; error: string }> {
  const end = Date.now() + maxMs;
  let body: { status: string; error: string } = { status: 'pending', error: '' };
  while (Date.now() < end) {
    body = await (await request.get(`/api/workflow/status/${jobId}`)).json();
    if (['completed', 'completed_with_errors', 'failed', 'cancelled'].includes(body.status)) break;
    await new Promise((r) => setTimeout(r, 3000));
  }
  return body;
}

/** The bundled vintage CSV, optionally one plant only, sorted by date (then as_of_date). */
function vintageCsv(onlyGroup: string | null): Buffer {
  const csvPath = join(HERE, '..', '..', '..', 'backend', 'sample_data', 'gdist_fvm_vintage.csv');
  const lines = readFileSync(csvPath, 'utf8').trim().split(/\r?\n/);
  const header = lines[0].split(',');
  const gi = header.indexOf('group');
  const di = header.indexOf('date');
  const vi = header.indexOf('as_of_date');
  let rows = lines.slice(1).map((l) => l.split(','));
  if (onlyGroup) rows = rows.filter((r) => r[gi] === onlyGroup);
  rows.sort((a, b) => (a[di] + a[gi] + a[vi]).localeCompare(b[di] + b[gi] + b[vi]));
  const strip = (cells: string[]) => (onlyGroup ? cells.filter((_, i) => i !== gi) : cells);
  return Buffer.from([strip(header), ...rows.map(strip)].map((c) => c.join(',')).join('\n') + '\n');
}

/** Session-only upload (save=false: no sidecar, not listed in Saved Datasets). */
async function uploadSessionOnly(request: APIRequestContext, name: string, buffer: Buffer): Promise<string> {
  const res = await request.post('/api/data/upload?save=false', {
    multipart: { file: { name, mimeType: 'text/csv', buffer } },
  });
  expect(res.ok(), await res.text()).toBeTruthy();
  return (await res.json()).file_id as string;
}

async function dismissTour(page: Page) {
  const skip = page.getByRole('button', { name: /skip tour/i });
  if (await skip.isVisible({ timeout: 2_000 }).catch(() => false)) await skip.click();
}

async function seedFresh(page: Page) {
  await page.addInitScript(() => {
    if (sessionStorage.getItem('__gdist_seeded')) return;
    sessionStorage.setItem('__gdist_seeded', '1');
    localStorage.clear();
    localStorage.setItem(
      'onboarding-storage',
      JSON.stringify({ state: { hasSeenWizard: true, showWizard: false }, version: 0 }),
    );
  });
}

function dataConfig(page: Page) {
  return page.evaluate(() => JSON.parse(localStorage.getItem('workflow-storage') ?? '{}').state?.dataConfig ?? {});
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
  await expect.poll(async () => (await dataConfig(page)).outcomeColumn).toBe(TARGET);
}

/** Open `urlPath` with `jobId` as the only run in history (and an optional Data-tab state). */
async function openJob(page: Page, jobId: string, urlPath: string, models: string[], dc?: Record<string, unknown>) {
  await page.addInitScript(
    ({ id, mods, cfg }) => {
      if (sessionStorage.getItem('__gdist_job')) return;
      sessionStorage.setItem('__gdist_job', '1');
      localStorage.setItem(
        'onboarding-storage',
        JSON.stringify({ state: { hasSeenWizard: true, showWizard: false }, version: 0 }),
      );
      localStorage.setItem(
        'workflow-storage',
        JSON.stringify({
          state: {
            ...(cfg ? { dataConfig: cfg } : {}),
            workflowHistory: [
              {
                id,
                name: 'GDIST spreads',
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
    { id: jobId, mods: models, cfg: dc ?? null },
  );
  await page.goto(urlPath);
  await dismissTour(page);
}

async function resultOf(request: APIRequestContext, jobId: string): Promise<Record<string, unknown>> {
  const body = await (await request.get(`/api/results/${jobId}`)).json();
  return (body.results ?? body) as Record<string, unknown>;
}

function statRows(body: unknown): Row[] {
  if (Array.isArray(body)) return body;
  const obj = body as Record<string, unknown>;
  return (obj.stats ?? obj.data ?? []) as Row[];
}

async function computeShap(request: APIRequestContext, jobId: string, modelId: string, group: string) {
  const send = () =>
    request.post('/api/interpret/shap/compute', {
      data: { workflow_id: jobId, model_id: modelId, group },
      timeout: 300_000,
    });
  let res = await send();
  for (let attempt = 0; res.status() === 409 && attempt < 40; attempt += 1) {
    await new Promise((r) => setTimeout(r, 6_000));
    res = await send();
  }
  return res;
}

const SHOTS = process.env.GDIST_SHOTS ?? '';
async function shot(page: Page, name: string) {
  if (SHOTS) await page.screenshot({ path: `${SHOTS}/${name}.png`, fullPage: true });
}

const jobs = { core: '', tuned: '', asofNw: '', revs: '' };
const uploads = { nw: '', panel: '' };

// Serial on a fresh run (one beforeAll); default when reusing jobs, so one failure does not skip the rest.
test.describe.configure({ mode: process.env.GDIST_JOBS ? 'default' : 'serial' });

test.describe('example-gdist real-use audit', () => {
  test.use({ viewport: { width: 1440, height: 1000 } });

  test.beforeAll(async ({ request }) => {
    test.setTimeout(600_000);
    const reuse = JSON.parse(process.env.GDIST_JOBS ?? '{}') as Record<string, string>;
    uploads.nw = reuse.nw ?? (await uploadSessionOnly(request, 'gdist_vintage_goe_nw_sorted.csv', vintageCsv('GOE_NW')));
    uploads.panel = reuse.panel ?? (await uploadSessionOnly(request, 'gdist_vintage_sorted.csv', vintageCsv(null)));
    const specs: Record<keyof typeof jobs, unknown> = {
      core: runPayload(DATASET, [LINEAR, FOREST, BOOST, ARIMA]),
      tuned: runPayload(
        DATASET,
        [
          { ...FOREST, params: { trees: 100, min_n: { type: 'tune', range: [2, 20] } } },
          {
            ...LINEAR,
            params: {
              penalty: { type: 'tune', range: [0.001, 1.0], scale: 'log' },
              mixture: { type: 'tune', range: [0, 1] },
            },
          },
        ],
        {
          extra: {
            tuning: { method: 'tune_grid', grid_levels: 3 },
            cv: { type: 'time_series_cv', enabled: true, initial: 600, assess: 90, skip: 90, slices: 3, cumulative: true },
          },
        },
      ),
      asofNw: runPayload(uploads.nw, [LINEAR, FOREST], {
        fitMode: 'standard',
        group: false,
        extra: { as_of: { ...AS_OF, date_column: 'date' } },
      }),
      revs: runPayload(uploads.panel, [LINEAR]),
    };
    for (const key of Object.keys(jobs) as Array<keyof typeof jobs>) {
      jobs[key] = reuse[key] ?? (await startJob(request, specs[key]));
    }
    for (const key of Object.keys(jobs) as Array<keyof typeof jobs>) {
      const { status, error } = await waitJob(request, jobs[key], 540_000);
      expect(['completed', 'completed_with_errors'], `${key} run ${jobs[key]} ended ${status}: ${error}`).toContain(status);
    }
    console.log('GDIST JOBS', JSON.stringify({ ...jobs, ...uploads }));
  });

  test.afterAll(async ({ request }) => {
    if (process.env.GDIST_JOBS) return;
    for (const id of Object.values(uploads)) {
      if (id) await request.delete(`/api/data/datasets/${id}?delete_data=true`);
    }
  });

  // ---------------------------------------------------------------- 1. Data
  test('Data: the panel example loads with its saved roles and validates clean', async ({ page, request }) => {
    await loadExample(page);
    const dc = await dataConfig(page);
    expect(dc.selectedFileId).toBe(DATASET);
    expect(dc.dateColumn).toBe('date');
    expect(dc.groupColumn).toBe('group');
    await expect(page.getByText(/2,?922 rows/).filter({ visible: true }).first()).toBeVisible({ timeout: 30_000 });
    await shot(page, '01-data');
    const v = await (await request.get(`/api/data/validate/${DATASET}?target=${TARGET}&date=date&group=group`)).json();
    expect(v.overall_status).toBe('pass');
  });

  test('Data: the vintage example links its vintage role, so its revisions are not called unexplained repeats', async ({ page }) => {
    await loadExample(page, VINTAGE);
    // The saved 'vintage' role reaches the As-of card, so the Data tab validates with it: each
    // (group, date, as_of_date) row is unique. The missing snapshot is warned about before Run
    // (see the Build test below), not here.
    await expect.poll(async () => (await dataConfig(page)).asOf?.vintageColumn, { timeout: 30_000 }).toBe('as_of_date');
    await expect(page.getByTestId('repeated-dates-warning')).toHaveCount(0);
    await shot(page, '01-data-vintage');
  });

  test('DEFECT P8 Data: the saved vintage role does not reach the As-of card', async ({ page }) => {
    await loadExample(page, VINTAGE);
    const dc = await dataConfig(page);
    expect(dc.columnRoles.find((r: Row) => r.column === 'as_of_date')?.role).toBe('vintage');
    expect(dc.asOf?.vintageColumn).toBe('as_of_date');
  });

  // ---------------------------------------------------------------- 2. Explore
  test('Explore: correlation per plant, autocorrelation card, as-of panels', async ({ page, request }) => {
    test.setTimeout(180_000);
    await loadExample(page);
    await page.goto('/exploration');
    await dismissTour(page);
    await expect(page.getByText('Top Correlations', { exact: true })).toBeVisible({ timeout: 90_000 });
    const rows = page.getByLabel('Correlation rows');
    await expect(rows).toBeVisible();
    await expect(rows).toContainText('GOE_MED');
    const card = page.getByTestId('autocorrelation-card');
    await card.scrollIntoViewIfNeeded();
    await expect(card).toBeVisible({ timeout: 30_000 });
    await expect(page.getByTestId('autocorrelation-summary')).toBeVisible({ timeout: 30_000 });
    await shot(page, '02-explore');
    const panels = await request.get(
      `/api/data/explore/${VINTAGE}/as-of-panels?vintage_column=as_of_date&date_column=date&group_column=group&columns=diesel_crack&columns=${TARGET}&panels=3`,
    );
    expect(panels.ok(), await panels.text()).toBeTruthy();
    const body = await panels.json();
    expect(body.panels).toHaveLength(3);
    // The last panel is the latest vintage: one row per plant and date.
    expect(body.panels[2].rows).toBe(2922);
  });

  // ---------------------------------------------------------------- 3. Feature Selection
  test('Feature Selection: pooled starter set + p-value, 3 stability folds, recovers the drivers, Apply', async ({ page }) => {
    test.setTimeout(300_000);
    await loadExample(page);
    await page.goto('/feature-selection');
    await dismissTour(page);
    await expect(page.getByRole('heading', { name: 'Feature selection', level: 2 })).toBeVisible({ timeout: 60_000 });
    await page.getByTestId('fs-starter-set').click();
    const search = page.getByLabel('Search methods');
    await search.fill('step_pvalue');
    await page.getByLabel('Select step_pvalue').check();
    await search.fill('');
    await page.locator('#fs-stability-folds').selectOption('3');
    await page.getByTestId('fs-run').click();
    const results = page.getByTestId('fs-results-table');
    await expect(results).toBeVisible({ timeout: 240_000 });
    const methodRows = results.locator('tbody tr').filter({ hasText: /step_/ });
    await expect(methodRows).toHaveCount(6);
    await expect(methodRows.filter({ hasText: 'OK' })).toHaveCount(6);
    expect(await page.getByTestId('fs-consensus-table').locator('tbody tr').count()).toBeGreaterThanOrEqual(TRUE_DRIVERS.length);
    await expect(page.getByText(/stacked them in one table/).first()).toBeVisible();
    await shot(page, '03-fs-pooled');
    await page.getByTestId('fs-apply').click();
    const formula = page.getByTestId('fs-apply-new-formula');
    await expect(formula).toContainText(`${TARGET} ~ `);
    // The majority rule keeps every true driver.
    for (const d of TRUE_DRIVERS) await expect(formula).toContainText(d);
    await page.getByTestId('fs-apply-confirm-button').click();
    await expect
      .poll(() =>
        page.evaluate(() => JSON.parse(localStorage.getItem('workflow-storage') ?? '{}').state?.recipes?.[0]?.formula),
      )
      .toContain('diesel_crack');
  });

  test('Feature Selection: per plant, cross-group consensus', async ({ page }) => {
    test.setTimeout(300_000);
    await loadExample(page);
    await page.goto('/feature-selection');
    await dismissTour(page);
    await expect(page.getByRole('heading', { name: 'Feature selection', level: 2 })).toBeVisible({ timeout: 60_000 });
    await page.getByTestId('fs-starter-set').click();
    await page.getByTestId('fs-per-group-toggle').check();
    await expect(page.getByTestId('fs-group-picker').locator('input[type="checkbox"]')).toHaveCount(2, { timeout: 30_000 });
    await page.getByTestId('fs-run').click();
    const matrix = page.getByTestId('fs-group-matrix');
    await expect(matrix).toBeVisible({ timeout: 240_000 });
    await expect(page.getByTestId('fs-cross-group-table').locator('tbody tr')).toHaveCount(20);
    await shot(page, '03-fs-per-group');
  });

  test('DEFECT Feature Selection: per plant, the starter set keeps 10 of 11 noise columns in both plants', async ({ request }) => {
    test.fail(true, 'step_zv / step_vif / step_select_corr keep every non-degenerate column and vote, so they alone reach the per-group majority (3 of 6)');
    const res = await request.post('/api/feature-selection/run', {
      data: {
        file_id: DATASET,
        outcome: TARGET,
        date_column: 'date',
        group_column: 'group',
        per_group: true,
        methods: ['step_zv', 'step_vif', 'step_select_corr', 'step_select_lasso', 'step_filter_rf_importance', 'step_pvalue'].map(
          (step) => ({ step }),
        ),
      },
    });
    expect(res.ok(), await res.text()).toBeTruthy();
    const body = await res.json();
    const cross = body.cross_group_consensus as Array<{ column: string; n_groups_kept: number }>;
    const noiseKeptEverywhere = cross.filter((r) => NOISE.includes(r.column) && r.n_groups_kept === 2).map((r) => r.column);
    // Observed: 10 noise columns kept in both plants, while brent (a true driver) is kept in one.
    expect(noiseKeptEverywhere, JSON.stringify(cross)).toEqual([]);
  });

  // ---------------------------------------------------------------- 4. Build & Execute
  test('Build: the builder opens on the example', async ({ page }) => {
    await loadExample(page);
    await page.goto('/workflow/build');
    await dismissTour(page);
    await expect(page.locator('#section-execute')).toBeVisible({ timeout: 30_000 });
    await shot(page, '04-build');
  });

  test('Build: the nested run has a finite test RMSE per model per plant', async ({ request }) => {
    const rows = statRows(await (await request.get(`/api/results/${jobs.core}/stats`)).json());
    const testRmse = rows.filter((r) => r.metric === 'rmse' && r.split === 'test');
    expect(testRmse).toHaveLength(CORE_MODELS.length * GROUPS.length);
    for (const r of testRmse) expect(Number.isFinite(Number(r.value)), JSON.stringify(r)).toBeTruthy();
    // Linear regression on the true linear DGP: test R2 about 0.65 (noise sd 8).
    const r2 = rows.filter((r) => r.metric === 'r_squared' && r.split === 'test' && r.model_id === LIN_ID);
    for (const r of r2) expect(Number(r.value)).toBeGreaterThan(0.5);
  });

  test('DEFECT Build: auto_arima drops every exogenous predictor (pmdarima 2 takes X, not exogenous)', async ({ request }) => {
    const result = await resultOf(request, jobs.core);
    const terms = (result.coefficients as Row[])
      .filter((r) => r.group === 'GOE_MED' && r.model_id === ARIMA_ID)
      .map((r) => String(r.variable));
    // Observed: ['ar.L1', 'ma.L1', 'sigma2'], test R2 -0.68 vs linear_reg 0.65.
    expect(terms).toEqual(expect.arrayContaining(['diesel_crack', 'brent']));
  });

  test('DEFECT Build: a run on the bundled vintage example fails at the time split (file sorted by as_of_date)', async ({ request }) => {
    test.setTimeout(240_000);
    const validate = await (await request.post('/api/workflow/validate', { data: runPayload(VINTAGE, [LINEAR]) })).json();
    // Pre-run validation passes the config.
    expect(validate.valid).toBe(true);
    const id = await startJob(request, runPayload(VINTAGE, [LINEAR], { extra: { as_of: { ...AS_OF, date_column: 'date', group_column: 'group' } } }));
    const { status, error } = await waitJob(request, id, 200_000);
    // Observed: failed, "Date column 'date' is not sorted in ascending order ..."
    expect(status, error).toBe('completed');
  });

  test('DEFECT Build: an as-of snapshot of a panel always fails the time split, even on a date-sorted file', async ({ request }) => {
    test.setTimeout(240_000);
    const id = await startJob(
      request,
      runPayload(uploads.panel, [LINEAR], { extra: { as_of: { ...AS_OF, date_column: 'date', group_column: 'group' } } }),
    );
    const { status, error } = await waitJob(request, id, 200_000);
    expect(status, error).toBe('completed');
  });

  test('DEFECT P8 Build: without an as-of snapshot every revision is fitted as its own row, with no warning', async ({ request }) => {
    const result = await resultOf(request, jobs.revs);
    const outputs = result.outputs as Row[];
    const train = outputs.filter((r) => r.split === 'train' && r.group === 'GOE_MED');
    const dates = new Set(train.map((r) => String(r.date)));
    // Precondition: three training rows per observation date.
    expect(train.length).toBeGreaterThan(dates.size * 2.5);
    const validate = await (await request.post('/api/workflow/validate', { data: runPayload(uploads.panel, [LINEAR]) })).json();
    const said = JSON.stringify([validate.warnings, result.workflow_errors, (result.metadata as Row).warnings]);
    expect(said).toMatch(/vintage|revision|as-of|repeated/i);
  });

  // ---------------------------------------------------------------- 4b. Tuning
  test('Tuning: the tuned nested run reports a finite CV RMSE and opens on Tuning', async ({ page, request }) => {
    test.setTimeout(180_000);
    const rows = statRows(await (await request.get(`/api/results/${jobs.tuned}/stats`)).json());
    const cv = rows.filter((r) => r.metric === 'rmse' && r.split === 'cv');
    expect(cv).toHaveLength(2);
    for (const r of cv) expect(Number.isFinite(Number(r.value))).toBeTruthy();
    await openJob(page, jobs.tuned, '/dashboard/tuning', ['rand_forest', 'linear_reg']);
    await expect(page.getByText('Selected configuration').first()).toBeVisible({ timeout: 90_000 });
    await shot(page, '04-tuning');
  });

  // ---------------------------------------------------------------- 5. Compare
  test('Compare: four models per plant, pair test and all-pairs matrix within one plant', async ({ page, request }) => {
    test.setTimeout(180_000);
    await openJob(page, jobs.core, '/dashboard/comparison', CORE_MODELS);
    await expect(page.getByText('Summary Statistics', { exact: true })).toBeVisible({ timeout: 90_000 });
    for (const id of CORE_MODELS) {
      await expect(page.getByText(new RegExp(`formula_1_${id}`)).filter({ visible: true }).first()).toBeVisible();
    }
    await expect(page.getByText('Pairwise Significance', { exact: true })).toBeVisible();
    const matrix = await request.get(`/api/results/${jobs.core}/diebold-mariano/matrix?group=GOE_NW`);
    expect(matrix.ok(), await matrix.text()).toBeTruthy();
    const body = await matrix.json();
    expect(body.pairs).toHaveLength(6);
    // linear_reg vs arima_reg in GOE_NW (RMSE 8.2 vs 20.7) is a clear difference.
    const tested = (body.pairs as Row[]).filter((p) => Number.isFinite(Number(p.p_value ?? p.p_adjusted)));
    expect(tested.length, JSON.stringify(body.pairs).slice(0, 800)).toBeGreaterThan(0);
    await page.getByRole('button', { name: 'Test all pairs', exact: true }).click();
    await expect(page.getByText(/p-value|adjusted/i).first()).toBeVisible({ timeout: 60_000 });
    await shot(page, '05-compare');
  });

  test('Compare: Stacking sub-tab opens and a nested linear + forest ensemble scores both plants', async ({ page, request }) => {
    test.setTimeout(240_000);
    const res = await request.post('/api/stacks/ensemble', {
      data: { workflow_id: jobs.core, model_ids: ['formula_1_linear_reg', 'formula_1_rand_forest'], kind: 'nested' },
      timeout: 200_000,
    });
    expect(res.ok(), await res.text()).toBeTruthy();
    const accuracy = (await res.json()).accuracy as Row[];
    expect(accuracy.length).toBeGreaterThanOrEqual(2);
    for (const r of accuracy) expect(Number.isFinite(Number(r.rmse)), JSON.stringify(r)).toBeTruthy();
    await openJob(page, jobs.core, '/dashboard/comparison', CORE_MODELS);
    await expect(page.getByText('Summary Statistics', { exact: true })).toBeVisible({ timeout: 90_000 });
    await page.getByRole('button', { name: 'Stacking', exact: true }).first().click();
    await expect(page.getByText(/ensemble|stack/i).filter({ visible: true }).nth(1)).toBeVisible({ timeout: 60_000 });
    await shot(page, '05-stacking');
  });

  // ---------------------------------------------------------------- 6. Details / Explain
  test('Model Details: residual diagnostics for one plant', async ({ page }) => {
    await openJob(page, jobs.core, '/dashboard/details', CORE_MODELS);
    await expect(page.getByText('Selected Model', { exact: true })).toBeVisible({ timeout: 90_000 });
    await expect(page.getByText('Residual Diagnostics', { exact: true })).toBeVisible({ timeout: 30_000 });
    await shot(page, '06-details');
  });

  test('Explain: SHAP for the forest in GOE_NW, unsupported for ARIMA, Relationships and Story', async ({ page, request }) => {
    test.setTimeout(420_000);
    const arimaStatus = await request.post('/api/interpret/shap/status', {
      data: { workflow_id: jobs.core, model_id: ARIMA_ID, group: 'GOE_NW' },
    });
    expect((await arimaStatus.json()).state).toBe('unsupported');
    const computed = await computeShap(request, jobs.core, FOREST_ID, 'GOE_NW');
    expect(computed.ok(), await computed.text()).toBeTruthy();

    await openJob(page, jobs.core, '/dashboard/explain', CORE_MODELS);
    await expect(page.getByText('Selected Model', { exact: true })).toBeVisible({ timeout: 90_000 });
    const picker = page.getByText('Selected Model', { exact: true }).locator('xpath=..').locator('select').first();
    const forest = (await picker.locator('option').allTextContents()).find((o) => o.includes('rand_forest (GOE_NW)'))!;
    await picker.selectOption({ label: forest });
    await expect(page.locator('.js-plotly-plot').first()).toBeVisible({ timeout: 150_000 });
    await shot(page, '06-shap');
    await page.getByRole('button', { name: 'Relationships', exact: true }).click();
    const generate = page.getByRole('button', { name: 'Generate', exact: true });
    if (await generate.isVisible({ timeout: 15_000 }).catch(() => false)) await generate.click();
    await expect(page.locator('.js-plotly-plot').last()).toBeVisible({ timeout: 90_000 });
    await shot(page, '06-relationships');
    await page.getByRole('button', { name: 'Story', exact: true }).click();
    await page.getByRole('button', { name: 'Generate', exact: true }).click();
    await expect(page.getByText('Key Drivers', { exact: true })).toBeVisible({ timeout: 120_000 });
    await shot(page, '06-story');
  });

  // ---------------------------------------------------------------- 7. Forecast / What-If / Optimise
  test('Forecast: a short horizon with the hold-last-value scenario', async ({ page }) => {
    test.setTimeout(240_000);
    await openJob(page, jobs.core, '/dashboard/forecast', CORE_MODELS);
    const generate = page.getByRole('button', { name: 'Generate Forecast' });
    await expect(generate).toBeVisible({ timeout: 60_000 });
    await generate.click();
    await expect(page.getByText('This model needs future predictor values').first()).toBeVisible({ timeout: 60_000 });
    await page.getByLabel('Hold each predictor at its last value').first().check();
    await generate.click();
    await expect(page.getByTestId('forecast-result-horizon')).toContainText('12 steps', { timeout: 120_000 });
    await shot(page, '07-forecast');
  });

  test('What-If: moving diesel_crack changes the prediction', async ({ page }) => {
    test.setTimeout(180_000);
    await openJob(page, jobs.core, '/dashboard/whatif', CORE_MODELS);
    await expect(page.getByText('What-If Analysis', { exact: true })).toBeVisible({ timeout: 60_000 });
    const box = page.getByLabel('diesel_crack value', { exact: true });
    await expect(box).toBeVisible({ timeout: 60_000 });
    await box.fill('30');
    await box.press('Enter');
    await expect(page.getByText('vs Baseline').first()).toBeVisible({ timeout: 60_000 });
    await shot(page, '07-whatif');
  });

  test('Optimise: refinery_utilization within bounds on the linear model', async ({ page }) => {
    test.setTimeout(180_000);
    await openJob(page, jobs.core, '/dashboard/optimise', CORE_MODELS);
    const tab = page.getByTestId('optimise-tab');
    await expect(tab).toBeVisible({ timeout: 60_000 });
    const picker = tab.getByLabel('Select model to optimise');
    const linear = (await picker.locator('option').allTextContents()).find((o) => o.includes('linear_reg'))!;
    await picker.selectOption({ label: linear });
    const panel = tab.getByTestId('optimise-panel');
    await panel.getByLabel('Include refinery_utilization', { exact: true }).check();
    await panel.getByTestId('optimise-run').click();
    await expect(panel.getByTestId('optimise-result')).toBeVisible({ timeout: 120_000 });
    await expect(panel.getByTestId('optimise-best-refinery_utilization')).toHaveText(/^-?[\d,]*\.\d{3}$/);
    await shot(page, '07-optimise');
  });

  // ---------------------------------------------------------------- Backtest (as-of)
  test('Backtest: VintageCV on the GOE_NW as-of run reports finite RMSE and a Drift Summary', async ({ page }) => {
    test.setTimeout(360_000);
    await openJob(page, jobs.asofNw, '/dashboard/backtest', ['linear_reg', 'rand_forest'], {
      selectedFileId: uploads.nw,
      dateColumn: 'date',
      groupColumn: null,
      asOf: { vintageColumn: 'as_of_date', asOfDate: AS_OF.as_of_date, selection: 'latest' },
    });
    await expect(page.getByText('Vintage Backtesting', { exact: true })).toBeVisible({ timeout: 60_000 });
    await expect(page.getByLabel('Vintage column (as-of)', { exact: true })).toHaveValue('as_of_date');
    await page.getByRole('button', { name: /Run Backtest|Running/ }).click();
    await expect(page.getByRole('button', { name: /Run Backtest/ })).toBeEnabled({ timeout: 240_000 });
    await expect(page.getByText(/Failed to run backtest|Backtest failed|several series/)).toHaveCount(0);
    await expect(page.getByText(/^Summary Metrics/)).toBeVisible();
    const rmseRow = page.locator('tr', { has: page.getByText('RMSE', { exact: true }) }).first();
    const average = (await rmseRow.locator('td').nth(1).innerText()).trim();
    expect(Number.isFinite(Number(average)), `RMSE average is "${average}"`).toBeTruthy();
    await expect(page.getByText(/^Drift Summary/).first()).toBeVisible({ timeout: 60_000 });
    await shot(page, '08-backtest');
  });

  test('DEFECT P1 Backtest: the two-plant vintage example is refused as "several series"; the tab has no group choice', async ({
    page,
    request,
  }) => {
    test.setTimeout(240_000);
    test.fail(true, 'backtest.py refuses a table with repeated (date, as_of_date) pairs and passes group_column=None; BacktestTab offers no group');
    const res = await request.post('/api/backtest/run', {
      data: {
        data_file_id: VINTAGE,
        workflow_id: jobs.revs,
        vintage_cv: { vintage_col: 'as_of_date', date_col: 'date', initial: '2 years', assess: '3 months', skip: '3 months', slice_limit: 3 },
        as_of: AS_OF,
      },
      timeout: 200_000,
    });
    // Observed: 422 "... (4383 such pairs), so it holds several series ..."
    expect(res.status(), await res.text()).toBe(200);
    await openJob(page, jobs.revs, '/dashboard/backtest', ['linear_reg'], {
      selectedFileId: VINTAGE,
      dateColumn: 'date',
      groupColumn: 'group',
      asOf: { vintageColumn: 'as_of_date', asOfDate: AS_OF.as_of_date, selection: 'latest' },
    });
    await expect(page.getByText('Vintage Backtesting', { exact: true })).toBeVisible({ timeout: 60_000 });
    await expect(page.getByLabel(/group/i).first()).toBeVisible({ timeout: 10_000 });
  });

  // ---------------------------------------------------------------- 8. Reports
  test('Reports: Model Comparison template exports HTML; header Export answers', async ({ page, request }) => {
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
    await shot(page, '09-reports');
    const snap = await request.get(`/api/export/dashboard-snapshot?job_id=${jobs.core}`);
    expect(snap.status(), (await snap.text()).slice(0, 300)).toBeLessThan(500);
  });

  // ---------------------------------------------------------------- 9. Experiments
  test('Experiments: the run is listed, can be named, reopened and its settings loaded', async ({ page }) => {
    test.setTimeout(180_000);
    await openJob(page, jobs.core, '/dashboard/experiments', CORE_MODELS);
    const tab = page.getByTestId('experiments-tab');
    await expect(tab).toBeVisible({ timeout: 90_000 });
    const row = tab.locator(`[data-testid="experiments-row"][data-job-id="${jobs.core}"]`);
    await expect(row).toBeVisible({ timeout: 60_000 });
    await expect(row).toContainText('arima_reg');
    await row.getByRole('button', { name: /^(Name|Rename) run of/ }).click();
    await row.getByRole('textbox').fill('gdist audit core');
    await row.getByRole('button', { name: 'Save the name' }).click();
    await expect(row.getByTestId('experiments-name')).toHaveText('gdist audit core', { timeout: 15_000 });
    await row.getByRole('button', { name: /^Load settings of run of/ }).click();
    // A confirm step asks before the builder's settings are replaced.
    await row.getByRole('button', { name: 'Replace', exact: true }).click();
    await expect
      .poll(async () => (await dataConfig(page)).selectedFileId, { timeout: 30_000 })
      .toBe(DATASET);
    await shot(page, '10-experiments-load');
    await openJob(page, jobs.core, '/dashboard/experiments', CORE_MODELS);
    const again = page.getByTestId('experiments-tab').locator(`[data-testid="experiments-row"][data-job-id="${jobs.core}"]`);
    await again.getByRole('button', { name: /^Reopen run of/ }).click();
    await expect(page.getByText('Summary Statistics', { exact: true })).toBeVisible({ timeout: 90_000 });
  });
});
