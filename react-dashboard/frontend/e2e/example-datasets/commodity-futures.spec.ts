import { readFileSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { test, expect, type APIRequestContext, type Page } from '@playwright/test';

/**
 * Real-use audit of the dashboard on the bundled `example-commodity_futures`
 * panel: 24 commodity futures, daily OHLCV, uneven histories (Orange Juice
 * 704 rows from 2021-09, Cocoa 6,137 rows from 2000-01), 135,295 rows in all,
 * stored commodity by commodity (each block in date order).
 *
 * EDA (Data, Explore, Feature Selection) runs on the full saved example.
 * Modelling runs on session-only uploads (POST /api/data/upload?save=false, no
 * sidecar is left behind), sorted by date because a time split on the example
 * as stored fails (see the first DEFECT test):
 *   subset   Corn, Crude Oil, Gold, last three years (2021-06-25..2024-06-24, 2,261 rows)
 *   full     all 24 commodities, every row, sorted by date
 *
 * Runs (real backend, started in beforeAll):
 *   nested3  subset, nested per commodity: linear_reg + rand_forest + boost_tree + arima_reg,
 *            recipe close ~ volume + step_lag(close, volume; 1,5) + step_rm(volume) + step_naomit,
 *            80/20 time split
 *   tuned3   subset, nested, tune_grid on rand_forest min_n over time_series_cv folds
 *   all24    full, nested linear_reg on every commodity (P7: many, uneven groups)
 *   skip24   full, nested linear_reg, min_group_size 4900 (18 commodities skipped, 5 fitted), started alone
 *
 * Tests named "DEFECT ..." are marked test.fail(): each asserts the behaviour
 * the dashboard should have, so it fails today and passes once fixed.
 */

const HERE = dirname(fileURLToPath(import.meta.url));
const CSV = join(HERE, '..', '..', '..', 'backend', 'sample_data', 'commodity_futures.csv');
const DATASET = 'example-commodity_futures';
const SUBSET = ['Corn', 'Crude Oil', 'Gold'];
const SUBSET_FROM = '2021-06-25';
const ROLES = { target: 'close', date: 'date', group: 'commodity', predictors: ['volume'] };

type ModelConfig = { name: string; model_type: string; engine: string; params: Record<string, unknown> };
const LINEAR: ModelConfig = { name: 'Linear Regression', model_type: 'linear_reg', engine: 'sklearn', params: {} };
const FOREST: ModelConfig = { name: 'Random Forest', model_type: 'rand_forest', engine: 'sklearn', params: { trees: 100 } };
const BOOST: ModelConfig = { name: 'XGBoost', model_type: 'boost_tree', engine: 'xgboost', params: { trees: 100 } };
const ARIMA: ModelConfig = { name: 'ARIMA', model_type: 'arima_reg', engine: 'auto_arima', params: {} };

// Tomorrow's close from today's information: lagged close and lagged volume, no same-day OHLC.
const STEPS = [
  { type: 'step_lag', params: { lags: '1,5' }, columns: { columns: ['close', 'volume'] } },
  { type: 'step_rm', params: {}, columns: { columns: ['volume'] } },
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
    recipes: [{ name: 'base', formula: 'close ~ volume', steps: STEPS }],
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
  // /api/workflow/run is rate limited (shared by every client): wait and retry.
  let run = await request.post('/api/workflow/run', { data: payload });
  for (let attempt = 0; run.status() === 429 && attempt < 12; attempt += 1) {
    await new Promise((r) => setTimeout(r, 10_000));
    run = await request.post('/api/workflow/run', { data: payload });
  }
  expect(run.ok(), await run.text()).toBeTruthy();
  return (await run.json()).job_id as string;
}

async function waitJob(request: APIRequestContext, jobId: string, maxMs: number) {
  const end = Date.now() + maxMs;
  let body: { status: string; error?: string | null } = { status: 'pending' };
  while (Date.now() < end) {
    body = await (await request.get(`/api/workflow/status/${jobId}`)).json();
    if (['completed', 'completed_with_errors', 'failed', 'cancelled'].includes(body.status)) break;
    await new Promise((r) => setTimeout(r, 3000));
  }
  return body;
}

/** The example's rows for `commodities` (all when null) from `from`, sorted by date, as CSV. */
function exampleCsv(commodities: string[] | null, from: string | null): { buffer: Buffer; rows: number } {
  const lines = readFileSync(CSV, 'utf8').trim().split('\n');
  const header = lines[0].split(',');
  const ci = header.indexOf('commodity');
  const di = header.indexOf('date');
  const rows = lines
    .slice(1)
    .map((l) => l.split(','))
    .filter((c) => (!commodities || commodities.includes(c[ci])) && (!from || c[di] >= from));
  rows.sort((a, b) => (a[di] < b[di] ? -1 : a[di] > b[di] ? 1 : a[ci] < b[ci] ? -1 : a[ci] > b[ci] ? 1 : 0));
  const text = [header.join(','), ...rows.map((c) => c.join(','))].join('\n') + '\n';
  return { buffer: Buffer.from(text), rows: rows.length };
}

/** Upload a session-only file (save=false: no .meta.json sidecar, not in the saved list). */
async function uploadSessionOnly(request: APIRequestContext, name: string, csv: { buffer: Buffer; rows: number }) {
  const res = await request.post('/api/data/upload?save=false', {
    multipart: { file: { name, mimeType: 'text/csv', buffer: csv.buffer } },
  });
  expect(res.ok(), await res.text()).toBeTruthy();
  const body = await res.json();
  expect(body.rows).toBe(csv.rows);
  return body.file_id as string;
}

async function dismissTour(page: Page) {
  const skip = page.getByRole('button', { name: /skip tour/i });
  if (await skip.isVisible({ timeout: 2_000 }).catch(() => false)) await skip.click();
}

async function seedFresh(page: Page) {
  await page.addInitScript(() => {
    if (sessionStorage.getItem('__commodity_seeded')) return;
    sessionStorage.setItem('__commodity_seeded', '1');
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
  await expect(page.getByText('Dataset loaded')).toBeVisible({ timeout: 60_000 });
  await expect
    .poll(() =>
      page.evaluate(() => JSON.parse(localStorage.getItem('workflow-storage') ?? '{}').state?.dataConfig?.outcomeColumn),
    )
    .toBe('close');
}

/** Open `urlPath` with `jobId` as the only run in history. */
async function openJob(page: Page, jobId: string, urlPath: string, models: string[]) {
  await page.addInitScript(
    ({ id, mods }) => {
      if (sessionStorage.getItem('__commodity_job')) return;
      sessionStorage.setItem('__commodity_job', '1');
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
                name: 'Commodity futures',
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

const SHOTS = process.env.COMMODITY_SHOTS ?? '';
async function shot(page: Page, name: string) {
  if (SHOTS) await page.screenshot({ path: `${SHOTS}/${name}.png`, fullPage: true });
}

const jobs = { nested3: '', tuned3: '', all24: '', skip24: '' };
const files = { subset: '', full: '' };
const NESTED_MODELS = ['linear_reg', 'rand_forest', 'boost_tree', 'arima_reg'];
const LIN_ID = 'recipe_1_linear_reg | linear_reg';
const FOREST_ID = 'recipe_1_rand_forest | rand_forest';
const ARIMA_ID = 'recipe_1_arima_reg | arima_reg';

test.describe.configure({ mode: 'serial' });

test.describe('example-commodity_futures real-use audit', () => {
  test.use({ viewport: { width: 1440, height: 1000 } });

  test.beforeAll(async ({ request }) => {
    test.setTimeout(600_000);
    const reuse = JSON.parse(process.env.COMMODITY_JOBS ?? '{}') as Record<string, string>;
    files.subset = reuse.subset ?? (await uploadSessionOnly(request, 'commodity_3x3y.csv', exampleCsv(SUBSET, SUBSET_FROM)));
    files.full = reuse.full ?? (await uploadSessionOnly(request, 'commodity_all_sorted.csv', exampleCsv(null, null)));
    const specs: Record<keyof typeof jobs, unknown> = {
      nested3: runPayload(files.subset, [LINEAR, FOREST, BOOST, ARIMA]),
      tuned3: runPayload(
        files.subset,
        [{ ...FOREST, params: { trees: 100, min_n: { type: 'tune', range: [2, 20] } } }, LINEAR],
        {
          tuning: { method: 'tune_grid', grid_levels: 3 },
          cv: { type: 'time_series_cv', enabled: true, initial: 300, assess: 60, skip: 60, slices: 3, cumulative: true },
        },
      ),
      all24: runPayload(files.full, [LINEAR]),
      skip24: runPayload(files.full, [LINEAR], {}, { min_group_size: 4900 }),
    };
    // skip24 starts alone after the others: nested-fit warnings are caught with a
    // process-wide warnings.catch_warnings, so an overlapping run can lose them.
    const first: Array<keyof typeof jobs> = ['nested3', 'tuned3', 'all24'];
    for (const key of first) jobs[key] = reuse[key] ?? (await startJob(request, specs[key]));
    for (const key of first) {
      const { status } = await waitJob(request, jobs[key], 540_000);
      expect(['completed', 'completed_with_errors'], `${key} run ${jobs[key]} ended ${status}`).toContain(status);
    }
    jobs.skip24 = reuse.skip24 ?? (await startJob(request, specs.skip24));
    const { status } = await waitJob(request, jobs.skip24, 300_000);
    expect(['completed', 'completed_with_errors'], `skip24 run ended ${status}`).toContain(status);
    console.log('COMMODITY_JOBS', JSON.stringify({ ...files, ...jobs }));
  });

  // ---------------------------------------------------------------- 1. Data
  test('Data: the example loads with commodity as the group and close as the outcome', async ({ page, request }) => {
    await loadExample(page);
    const state = await page.evaluate(() => JSON.parse(localStorage.getItem('workflow-storage') ?? '{}').state);
    expect(state.dataConfig.selectedFileId).toBe(DATASET);
    expect(state.dataConfig.dateColumn).toBe('date');
    expect(state.dataConfig.groupColumn).toBe('commodity');
    await expect(page.getByText(/135,?295 rows/).filter({ visible: true }).first()).toBeVisible({ timeout: 30_000 });
    await shot(page, '01-data');
    const v = await (
      await request.get(`/api/data/validate/${DATASET}?target=close&date=date&group=commodity`)
    ).json();
    // No repeated dates within a commodity, and no group below 10% of the largest (704 vs 6,137).
    const cats = (v.warnings as Array<{ category: string }>).map((w) => w.category);
    expect(cats).not.toContain('repeated_dates');
    expect(cats).not.toContain('group_imbalance');
  });

  test('DEFECT Data: validation calls exchange holidays "critical" date gaps, read on the pooled calendar', async ({
    request,
  }) => {
    test.fail(true, '_detect_date_gaps de-duplicates dates across all commodities and flags every >3-day gap (long weekends) critical');
    const v = await (
      await request.get(`/api/data/validate/${DATASET}?target=close&date=date&group=commodity`)
    ).json();
    const gaps = (v.warnings as Array<{ category: string; severity: string; message: string }>).find(
      (w) => w.category === 'date_gaps',
    );
    // Observed: "160 gap(s) in date sequence (expected frequency: daily)", severity critical,
    // first gaps 2000-01-18 (Martin Luther King day), 2000-02-22 (Presidents' day) ...
    expect(gaps?.severity, JSON.stringify(gaps)).not.toBe('critical');
    expect(v.overall_status).not.toBe('critical');
  });

  test('DEFECT Data: outlier warnings pool 24 commodities with different price levels', async ({ request }) => {
    test.fail(true, 'validate_data computes one IQR over every row; the group column is ignored');
    const v = await (
      await request.get(`/api/data/validate/${DATASET}?target=close&date=date&group=commodity`)
    ).json();
    const outliers = (v.warnings as Array<{ category: string; column: string; message: string }>).filter(
      (w) => w.category === 'outliers',
    );
    // Observed: open / high / low "8.5% outliers" and volume "11.6%": the price levels of
    // Gold (~2,000) and Natural Gas (~3) differ, not the rows. Within a commodity there are far fewer.
    expect(outliers.map((w) => w.column), JSON.stringify(outliers)).not.toContain('open');
  });

  // ---------------------------------------------------------------- 2. Explore
  test('Explore: correlation starts on one commodity and the autocorrelation card reads one group', async ({ page }) => {
    test.setTimeout(240_000);
    await loadExample(page);
    await page.goto('/exploration');
    await dismissTour(page);
    await expect(page.getByText('Top Correlations', { exact: true })).toBeVisible({ timeout: 120_000 });
    const rows = page.getByLabel('Correlation rows');
    await expect(rows).toBeVisible();
    // Starts on the first group of the panel, not the 135k-row pooled table.
    await expect(rows).not.toHaveValue(/pooled|all/i);
    const card = page.getByTestId('autocorrelation-card');
    await card.scrollIntoViewIfNeeded();
    await expect(card).toBeVisible({ timeout: 60_000 });
    await expect(page.getByLabel('Autocorrelation group')).toBeVisible();
    await expect(page.getByTestId('autocorrelation-summary')).toBeVisible({ timeout: 60_000 });
    await shot(page, '02-explore');
  });

  // ---------------------------------------------------------------- 3. Feature Selection
  test('Feature Selection: pooled starter set on the 135k-row example', async ({ request }) => {
    test.setTimeout(300_000);
    const res = await request.post('/api/feature-selection/run', {
      data: {
        file_id: DATASET,
        outcome: 'close',
        date_column: 'date',
        group_column: 'commodity',
        methods: ['step_zv', 'step_vif', 'step_select_corr', 'step_select_lasso', 'step_filter_rf_importance'].map(
          (step) => ({ step }),
        ),
        n_jobs: -1,
      },
      timeout: 280_000,
    });
    expect(res.ok(), await res.text()).toBeTruthy();
    const body = await res.json();
    expect(body.n_rows_used).toBe(135295);
    expect(body.candidate_columns).toEqual(expect.arrayContaining(['open', 'high', 'low', 'volume']));
    for (const r of body.results as Row[]) expect(r.status, JSON.stringify(r)).toBe('ok');
    // A pooled run on a panel carries the stacked-groups warning.
    expect((body.warnings as string[]).join(' ')).toMatch(/stacked them in one table/);
  });

  test('Feature Selection: per commodity on three groups with 3 stability folds, then Apply', async ({ page }) => {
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
    await page.getByTestId('fs-per-group-toggle').check();
    const picker = page.getByTestId('fs-group-picker');
    await expect(picker).toBeVisible({ timeout: 60_000 });
    await page.getByTestId('fs-per-group-controls').getByRole('button', { name: 'None', exact: true }).click();
    for (const c of SUBSET) await picker.getByLabel(`Group ${c}`, { exact: true }).check();
    await page.locator('#fs-stability-folds').selectOption('3');
    // 6 methods x 3 groups x (1 + 3 folds).
    await expect(page.getByTestId('fs-task-count')).toContainText('72 tasks', { timeout: 30_000 });
    await page.getByTestId('fs-run').click();
    const matrix = page.getByTestId('fs-group-matrix');
    await expect(matrix).toBeVisible({ timeout: 240_000 });
    for (const c of SUBSET) await expect(matrix.getByRole('columnheader', { name: new RegExp(c) }).first()).toBeVisible();
    await expect(page.getByTestId('fs-cross-group-table').locator('tbody tr')).toHaveCount(4);
    await shot(page, '03-fs-per-group');
    await page.getByTestId('fs-apply').click();
    await expect(page.getByTestId('fs-apply-new-formula')).toContainText('close ~ ');
    await page.getByTestId('fs-apply-confirm-button').click();
    await expect
      .poll(() =>
        page.evaluate(() => JSON.parse(localStorage.getItem('workflow-storage') ?? '{}').state?.recipes?.[0]?.formula),
      )
      .toMatch(/^close ~ /);
  });

  test('DEFECT Feature Selection: every method recommends same-day high/low for close with no look-ahead warning', async ({
    request,
  }) => {
    test.fail(true, 'The example sidecar makes open/high/low predictors of close; nothing flags same-bar price columns');
    const res = await request.post('/api/feature-selection/run', {
      data: {
        file_id: DATASET,
        outcome: 'close',
        date_column: 'date',
        group_column: 'commodity',
        methods: [{ step: 'step_select_corr' }, { step: 'step_select_lasso' }],
      },
    });
    expect(res.ok(), await res.text()).toBeTruthy();
    const body = await res.json();
    // Observed kept: corr [high, volume], lasso [high]; warnings mention only the stacked groups.
    expect((body.warnings as string[]).join(' '), 'a warning that high/low bound the same bar as close').toMatch(
      /same (day|bar)|look-?ahead|leak/i,
    );
  });

  // ---------------------------------------------------------------- 4. Build & Execute
  test('Build: the builder opens on the example with a close recipe', async ({ page }) => {
    await loadExample(page);
    await page.goto('/workflow/build');
    await dismissTour(page);
    await expect(page.getByTestId('builder-header')).toBeVisible({ timeout: 30_000 });
    await expect(page.locator('#section-execute')).toBeVisible({ timeout: 30_000 });
    await shot(page, '04-build');
  });

  test('DEFECT Build: a time-split run on the example as stored fails "not sorted", and pre-run validation passes it', async ({
    request,
  }) => {
    test.setTimeout(180_000);
    const payload = runPayload(DATASET, [LINEAR]);
    const validate = await (await request.post('/api/workflow/validate', { data: payload })).json();
    const id = await startJob(request, payload);
    const end = await waitJob(request, id, 120_000);
    // Observed: validate {valid: true, warnings: []}; run failed with
    // "Date column 'date' is not sorted in ascending order ... Sort your data first with: data = data.sort_values('date')".
    expect(
      end.status === 'completed' || JSON.stringify(validate.warnings ?? []).includes('sort'),
      `${end.status}: ${end.error}`,
    ).toBeTruthy();
  });

  test('Build: the nested run has finite test RMSE for the three non-ARIMA models in every commodity', async ({
    request,
  }) => {
    const rows = statRows(await (await request.get(`/api/results/${jobs.nested3}/stats`)).json());
    const testRmse = rows.filter((r) => r.metric === 'rmse' && r.split === 'test' && r.model_id !== ARIMA_ID);
    expect(testRmse).toHaveLength(3 * SUBSET.length);
    for (const r of testRmse) expect(Number.isFinite(Number(r.value)), JSON.stringify(r)).toBeTruthy();
    expect(new Set(testRmse.map((r) => r.group))).toEqual(new Set(SUBSET));
  });

  test('DEFECT Build: arima_reg with a recipe has no test rows, and the run reports no error', async ({ request }) => {
    const result = await resultOf(request, jobs.nested3);
    const testRows = (result.outputs as Row[]).filter((r) => r.model_id === ARIMA_ID && r.split === 'test');
    const errors = (result.workflow_errors as Row[]) ?? [];
    expect(
      testRows.length > 0 || errors.some((e) => String(e.wflow_id).includes('arima')),
      `arima test rows ${testRows.length}, workflow_errors ${JSON.stringify(errors)}`,
    ).toBeTruthy();
  });

  test('DEFECT Build: nested fits use same-day open/high/low that the formula left out, and drop the close lags', async ({
    request,
  }) => {
    const result = await resultOf(request, jobs.nested3);
    const terms = (result.coefficients as Row[])
      .filter((r) => r.group === 'Gold' && r.model_id === LIN_ID)
      .map((r) => String(r.variable));
    // Observed: Intercept, open, high, low, volume_lag_1, volume_lag_5 (test RMSE 0.61 on Crude Oil).
    expect(terms, JSON.stringify(terms)).toEqual(expect.arrayContaining(['close_lag_1', 'close_lag_5']));
    expect(terms).not.toContain('high');
  });

  test('DEFECT P7 Build: a commodity whose rows all fall after the pooled time cut disappears without a word', async ({
    request,
  }) => {
    const rows = statRows(await (await request.get(`/api/results/${jobs.all24}/stats`)).json());
    const groups = new Set(rows.filter((r) => r.split === 'test').map((r) => String(r.group)));
    expect(groups.size).toBe(23);
    const result = await resultOf(request, jobs.all24);
    const notes = JSON.stringify([result.workflow_errors, (result.metadata as Row).warnings]);
    expect(groups.has('Orange Juice') || /Orange Juice/.test(notes), notes).toBeTruthy();
  });

  test('Tuning: the tuned nested run reports a finite pooled CV RMSE and opens on the Tuning tab', async ({
    page,
    request,
  }) => {
    test.setTimeout(180_000);
    const rows = statRows(await (await request.get(`/api/results/${jobs.tuned3}/stats`)).json());
    const cv = rows.filter((r) => r.metric === 'rmse' && r.split === 'cv');
    expect(cv.length).toBeGreaterThan(0);
    for (const r of cv) expect(Number.isFinite(Number(r.value))).toBeTruthy();
    const meta = (await resultOf(request, jobs.tuned3)).metadata as { warnings?: string[] };
    expect((meta.warnings ?? []).join(' ')).toMatch(/tuned once on folds pooled across all groups/);
    await openJob(page, jobs.tuned3, '/dashboard/tuning', ['rand_forest', 'linear_reg']);
    await expect(page.getByText('Selected configuration').first()).toBeVisible({ timeout: 90_000 });
    await shot(page, '04-tuning');
  });

  // ---------------------------------------------------------------- 5. Compare
  test('Compare: four models on three commodities, pair test and all-pairs matrix within one commodity', async ({
    page,
    request,
  }) => {
    test.setTimeout(180_000);
    await openJob(page, jobs.nested3, '/dashboard/comparison', NESTED_MODELS);
    await expect(page.getByText('Summary Statistics', { exact: true })).toBeVisible({ timeout: 90_000 });
    for (const id of NESTED_MODELS) {
      await expect(page.getByText(new RegExp(`recipe_1_${id}`)).filter({ visible: true }).first()).toBeVisible();
    }
    await expect(page.getByText('Pairwise Significance', { exact: true })).toBeVisible();
    await shot(page, '05-compare');
    const pooled = await request.get(`/api/results/${jobs.nested3}/diebold-mariano/matrix`);
    expect(pooled.status()).toBe(422);
    const gold = await request.get(`/api/results/${jobs.nested3}/diebold-mariano/matrix?group=Gold`);
    expect(gold.ok(), await gold.text()).toBeTruthy();
    const pairs = (await gold.json()).pairs as Array<{ status: string; p_value: number | null; reason?: string }>;
    // All six pairs of the four models: the recipe ARIMA now has test rows.
    expect(pairs).toHaveLength(6);
    const tested = pairs.filter((p) => p.status === 'tested');
    expect(tested.length).toBeGreaterThanOrEqual(3);
    for (const p of tested) expect(Number.isFinite(Number(p.p_value))).toBeTruthy();
    for (const p of pairs.filter((q) => q.status !== 'tested')) expect(p.reason, JSON.stringify(p)).toBeTruthy();
    await page.getByRole('button', { name: 'Test all pairs', exact: true }).click();
    await expect(page.getByText(/p-value|adjusted/i).first()).toBeVisible({ timeout: 60_000 });
    await shot(page, '05-compare-matrix');
  });

  test('Compare: Stacking sub-tab opens and a nested ensemble weights members within each commodity', async ({
    page,
    request,
  }) => {
    test.setTimeout(240_000);
    const res = await request.post('/api/stacks/ensemble', {
      data: { workflow_id: jobs.nested3, model_ids: ['recipe_1_linear_reg', 'recipe_1_boost_tree'], kind: 'nested' },
      timeout: 200_000,
    });
    expect(res.ok(), await res.text()).toBeTruthy();
    const body = await res.json();
    const accuracy = body.accuracy as Row[];
    expect(new Set(accuracy.map((r) => r.commodity ?? r.group))).toEqual(new Set(SUBSET));
    for (const r of accuracy) expect(Number.isFinite(Number(r.rmse)), JSON.stringify(r)).toBeTruthy();
    await openJob(page, jobs.nested3, '/dashboard/comparison', NESTED_MODELS);
    await expect(page.getByText('Summary Statistics', { exact: true })).toBeVisible({ timeout: 90_000 });
    await page.getByRole('button', { name: 'Stacking', exact: true }).first().click();
    await expect(page.getByText(/ensemble|stack/i).filter({ visible: true }).nth(1)).toBeVisible({ timeout: 60_000 });
    await shot(page, '05-stacking');
  });

  test('DEFECT P7 Compare: the 23-commodity run (132k output rows) crashes the Comparison page', async ({ page }) => {
    test.setTimeout(180_000);
    const t0 = Date.now();
    await openJob(page, jobs.all24, '/dashboard/comparison', ['linear_reg']);
    // Observed: "Something Went Wrong ... Maximum call stack size exceeded" in place of the page.
    await expect(page.getByText('Summary Statistics', { exact: true })).toBeVisible({ timeout: 90_000 });
    const ms = Date.now() - t0;
    test.info().annotations.push({ type: 'P7', description: `all24 Compare opened in ${ms} ms` });
    expect(ms).toBeLessThan(60_000);
    await expect(page.getByText(/recipe_1_linear_reg/).filter({ visible: true }).first()).toBeVisible();
    await shot(page, '05-compare-all24');
  });

  test('P7 Compare: the 18 commodities skipped by min_group_size 4900 are named on the Comparison page', async ({
    page,
    request,
  }) => {
    test.setTimeout(180_000);
    const rows = statRows(await (await request.get(`/api/results/${jobs.skip24}/stats`)).json());
    // Cocoa, Coffee, Cotton, Rough Rice and Sugar have >= 4,900 training rows; Orange Juice has none.
    const fitted = new Set(rows.filter((r) => r.split === 'test').map((r) => r.group));
    expect(fitted.size).toBe(5);
    const errors = (await resultOf(request, jobs.skip24)).workflow_errors as Array<{ error: string; kind: string }>;
    const skipped = new Set(errors.filter((e) => e.kind === 'warning' && /Skipping this group/.test(e.error)).map((e) => e.error));
    expect(skipped.size).toBe(18);
    await openJob(page, jobs.skip24, '/dashboard/comparison', ['linear_reg']);
    await expect(page.getByText('Summary Statistics', { exact: true })).toBeVisible({ timeout: 90_000 });
    await expect(page.getByTestId('run-issues-banner')).toContainText("Group 'Platinum' has only 4295 samples", {
      timeout: 30_000,
    });
    await shot(page, '05-compare-skip');
  });

  test('DEFECT P7 Compare: 18 skip warnings fill two screens of Python-API boilerplate above the results', async ({
    page,
  }) => {
    test.setTimeout(180_000);
    test.fail(true, 'RunIssuesBanner prints every library warning in full (allow_pooled_fallback=True, min_group_size) with no summary or collapse');
    await openJob(page, jobs.skip24, '/dashboard/comparison', ['linear_reg']);
    const banner = page.getByTestId('run-issues-banner');
    await expect(banner).toBeVisible({ timeout: 90_000 });
    const box = await banner.boundingBox();
    // Observed: about 1,100 px tall at 1440 x 1000, before Filters & Options.
    expect(box?.height ?? 0).toBeLessThan(400);
  });

  // ---------------------------------------------------------------- 6. Details / Explain
  test('Model Details: residual diagnostics for one commodity', async ({ page }) => {
    await openJob(page, jobs.nested3, '/dashboard/details', NESTED_MODELS);
    await expect(page.getByText('Selected Model', { exact: true })).toBeVisible({ timeout: 90_000 });
    await expect(page.getByText('Residual Diagnostics', { exact: true })).toBeVisible({ timeout: 30_000 });
    await shot(page, '06-details');
  });

  test('Explain: SHAP status by model, the Gold forest picker, Relationships and the Story', async ({
    page,
    request,
  }) => {
    test.setTimeout(300_000);
    const arimaStatus = await request.post('/api/interpret/shap/status', {
      data: { workflow_id: jobs.nested3, model_id: ARIMA_ID, group: 'Gold' },
    });
    expect((await arimaStatus.json()).state).toBe('unsupported');
    const forestStatus = await request.post('/api/interpret/shap/status', {
      data: { workflow_id: jobs.nested3, model_id: FOREST_ID, group: 'Gold' },
    });
    expect(['computable', 'ready']).toContain((await forestStatus.json()).state);

    await openJob(page, jobs.nested3, '/dashboard/explain', NESTED_MODELS);
    await expect(page.getByText('Selected Model', { exact: true })).toBeVisible({ timeout: 90_000 });
    const picker = page.getByText('Selected Model', { exact: true }).locator('xpath=..').locator('select').first();
    const options = await picker.locator('option').allTextContents();
    // Four models x three commodities.
    expect(options.filter((o) => /\((Corn|Crude Oil|Gold)\)/.test(o)).length).toBe(12);
    const forest = options.find((o) => o.includes('rand_forest (Gold)'))!;
    expect(forest).toBeTruthy();
    await picker.selectOption({ label: forest });
    await expect(page.getByRole('button', { name: /Compute SHAP/ }).or(page.locator('.js-plotly-plot')).first()).toBeVisible({
      timeout: 60_000,
    });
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

  test('DEFECT Explain: SHAP says "computable" for a recipe model with lag features, then Compute fails 422', async ({
    request,
  }) => {
    test.setTimeout(300_000);
    const status = await request.post('/api/interpret/shap/status', {
      data: { workflow_id: jobs.nested3, model_id: FOREST_ID, group: 'Gold' },
    });
    expect((await status.json()).state).toBe('computable');
    const computed = await computeShap(request, jobs.nested3, FOREST_ID, 'Gold');
    // Observed: 422 "SHAP values could not be computed for this model"; the log shows
    // "Required base columns missing from new_data: {'volume_lag_1', 'volume_lag_5'}".
    expect(computed.ok(), await computed.text()).toBeTruthy();
  });

  // ---------------------------------------------------------------- 7. Forecast / What-If / Optimise
  test('Forecast: the panel lists the future predictors the Gold linear model needs and offers a template', async ({
    page,
    request,
  }) => {
    test.setTimeout(180_000);
    const inputs = await request.post('/api/forecast/inputs', {
      data: { workflow_id: jobs.nested3, horizon: 5, model_id: LIN_ID, group: 'Gold' },
    });
    expect(inputs.ok(), await inputs.text()).toBeTruthy();
    const body = await inputs.json();
    expect(body.steps).toBe(5);
    expect(Number.isFinite(Number(body.last_values.volume))).toBeTruthy();
    await openJob(page, jobs.nested3, '/dashboard/forecast', NESTED_MODELS);
    const generate = page.getByRole('button', { name: 'Generate Forecast' });
    await expect(generate).toBeVisible({ timeout: 60_000 });
    await generate.click();
    await expect(page.getByText(/This model needs future values of \d+ predictors?/).first()).toBeVisible({
      timeout: 60_000,
    });
    await expect(page.getByRole('button', { name: /Download template CSV/ })).toBeVisible();
    await shot(page, '07-forecast');
  });

  test('DEFECT Forecast: daily trading data gets no forecast dates, so "hold at last value" is disabled', async ({
    page,
    request,
  }) => {
    test.setTimeout(180_000);
    const inputs = await request.post('/api/forecast/inputs', {
      data: { workflow_id: jobs.nested3, horizon: 5, model_id: LIN_ID, group: 'Gold' },
    });
    const body = await inputs.json();
    // Observed: future_dates [], last_date 2023-11-14 (the training cut; the file runs to 2024-06-24).
    expect(body.future_dates, JSON.stringify(body)).toHaveLength(5);
    await openJob(page, jobs.nested3, '/dashboard/forecast', NESTED_MODELS);
    await page.getByRole('button', { name: 'Generate Forecast' }).click();
    await expect(page.getByLabel('Hold each predictor at its last value').first()).toBeEnabled({ timeout: 30_000 });
  });

  test('What-If: moving one driver for one commodity', async ({ page }) => {
    test.setTimeout(180_000);
    await openJob(page, jobs.nested3, '/dashboard/whatif', NESTED_MODELS);
    await expect(page.getByText('What-If Analysis', { exact: true })).toBeVisible({ timeout: 60_000 });
    await page.waitForTimeout(5_000);
    await shot(page, '07-whatif-open');
    const box = page.getByLabel(/ value$/).first();
    await expect(box).toBeVisible({ timeout: 60_000 });
    const current = Number(await box.inputValue());
    await box.fill(String(Number.isFinite(current) && current !== 0 ? current * 1.05 : 1));
    await box.press('Enter');
    await expect(page.getByText('vs Baseline').first()).toBeVisible({ timeout: 60_000 });
    await shot(page, '07-whatif');
  });

  test('Optimise: the linear model lags close, so the search is refused with the reason', async ({ page }) => {
    test.setTimeout(180_000);
    await openJob(page, jobs.nested3, '/dashboard/optimise', NESTED_MODELS);
    const tab = page.getByTestId('optimise-tab');
    await expect(tab).toBeVisible({ timeout: 60_000 });
    const picker = tab.getByLabel('Select model to optimise');
    const linear = (await picker.locator('option').allTextContents()).find((o) => o.includes('linear_reg'))!;
    await picker.selectOption({ label: linear });
    const panel = tab.getByTestId('optimise-panel');
    const include = panel.getByLabel('Include volume', { exact: true });
    await expect(include).toBeVisible({ timeout: 60_000 });
    await include.check();
    await shot(page, '07-optimise-setup');
    await panel.getByTestId('optimise-run').click();
    // The recipe lags the outcome, which one baseline row cannot supply: the route refuses and
    // says why instead of returning predict()'s generic failure.
    await expect(panel.getByText(/builds features from the outcome 'close'/)).toBeVisible({ timeout: 120_000 });
    await expect(panel.getByTestId('optimise-result')).toHaveCount(0);
    await shot(page, '07-optimise');
  });

  test('DEFECT Optimise: a nested run offers the group column and per-group constants as inputs to change', async ({
    page,
  }) => {
    test.setTimeout(180_000);
    test.fail(true, 'The input list includes commodity (the group), ticker and category, which are constant within each commodity model');
    await openJob(page, jobs.nested3, '/dashboard/optimise', NESTED_MODELS);
    const panel = page.getByTestId('optimise-tab').getByTestId('optimise-panel');
    await expect(panel.getByLabel(/^Include /).first()).toBeVisible({ timeout: 60_000 });
    // Observed: ticker (Levels: ZC=F), commodity (Levels: Corn), category, open, high, low, volume,
    // under GROUP "All groups (pooled)" on a run with one model per commodity.
    await expect(panel.getByLabel('Include commodity', { exact: true })).toHaveCount(0);
    await expect(panel.getByLabel('Include ticker', { exact: true })).toHaveCount(0);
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
    expect(html).toContain('recipe_1_boost_tree');
  });

  test('DEFECT P7 Reports: the Reports page never names the commodities the run skipped', async ({ page }) => {
    test.fail(true, 'The Reports page does not render RunIssuesBanner or any workflow warning');
    await openJob(page, jobs.skip24, '/dashboard/reports', ['linear_reg']);
    await expect(page.getByText('Choose a Template', { exact: true })).toBeVisible({ timeout: 60_000 });
    await expect(page.getByText(/Platinum/).first()).toBeVisible({ timeout: 15_000 });
  });

  test('DEFECT P7 Reports: the header Export snapshot of the skip run says nothing about the skipped commodities', async ({
    request,
  }) => {
    test.fail(true, 'export_dashboard_snapshot renders outputs/stats only, never workflow_errors warnings');
    const res = await request.post('/api/export/dashboard-snapshot', { data: { job_id: jobs.skip24 } });
    expect(res.ok(), await res.text()).toBeTruthy();
    // Strip embedded base64 (charts) first: a random "skipp" inside a data blob is not a notice.
    const text = (await res.text()).replace(/[A-Za-z0-9+/\\=]{200,}/g, '');
    expect(text).toMatch(/Platinum|skipped/i);
  });

  // ---------------------------------------------------------------- 9. Experiments
  test('Experiments: the run is listed, can be named and reopened', async ({ page }) => {
    test.setTimeout(180_000);
    await openJob(page, jobs.nested3, '/dashboard/experiments', NESTED_MODELS);
    const tab = page.getByTestId('experiments-tab');
    await expect(tab).toBeVisible({ timeout: 90_000 });
    const row = tab.locator(`[data-testid="experiments-row"][data-job-id="${jobs.nested3}"]`);
    await expect(row).toBeVisible({ timeout: 60_000 });
    await expect(row).toContainText('arima_reg');
    await row.getByRole('button', { name: /^(Name|Rename) run of/ }).click();
    await row.getByRole('textbox').fill('commodity audit nested3');
    await row.getByRole('button', { name: 'Save the name' }).click();
    await expect(row.getByTestId('experiments-name')).toHaveText('commodity audit nested3', { timeout: 15_000 });
    await shot(page, '09-experiments');
    await row.getByRole('button', { name: /^Load settings of run of/ }).click();
    const replace = row.getByRole('button', { name: 'Replace', exact: true });
    if (await replace.isVisible({ timeout: 5_000 }).catch(() => false)) await replace.click();
    await page.goto('/dashboard/experiments');
    await expect(row).toBeVisible({ timeout: 60_000 });
    await row.getByRole('button', { name: /^Reopen run of/ }).click();
    await expect(page.getByText('Summary Statistics', { exact: true })).toBeVisible({ timeout: 90_000 });
  });
});
