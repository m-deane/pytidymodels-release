import { test, expect, type APIRequestContext, type Page } from '@playwright/test';
import {
  FORMULA,
  PREDICTORS,
  cardTitled,
  modelSelect,
  openExplain,
  openModelDetails,
  refineryCsv,
} from './acceptance-evo-notes-2026-11/models/modelsRun';

/**
 * Model Details for a country of a pooled model.
 *
 * A standard fit with the country group role fits ONE model on every country
 * (refinery_margins.csv, Algeria + Denmark, walk-forward CV on). Selecting a
 * country must show:
 *  - CV Folds: the pooled model's 4 genuine folds, labelled
 *    "pooled · all groups" (the country has no folds of its own);
 *  - Performance Metrics: the country's own holdout RMSE (its test rows),
 *    not the pooled test RMSE, and a dash for the missing train score.
 * A global fit with SHAP explains each country with its own test rows only
 * (SHAP is a view of the Explain tab).
 */

type Row = Record<string, unknown>;

async function runJob(
  request: APIRequestContext,
  fitMode: 'standard' | 'global',
  generateShap: boolean,
): Promise<string> {
  const upload = await request.post('/api/data/upload', {
    multipart: {
      file: {
        name: `refinery_pooled_${fitMode}.csv`,
        mimeType: 'text/csv',
        buffer: refineryCsv(['Algeria', 'Denmark'], false),
      },
    },
  });
  expect(upload.ok(), await upload.text()).toBeTruthy();
  const { file_id: fileId } = await upload.json();
  const run = await request.post('/api/workflow/run', {
    data: {
      data_file_id: fileId,
      column_roles: { target: 'refinery_kbd', date: 'date', group: 'country', predictors: PREDICTORS },
      split_config: { type: 'initial_time_split', prop: 0.8 },
      recipes: [{ name: 'base', formula: FORMULA, steps: [] }],
      models: [{ name: 'Linear Regression', model_type: 'linear_reg', engine: 'sklearn', params: {} }],
      workflow_set: { mode: 'cross', fit_mode: fitMode, per_group_prep: true },
      tuning: { method: 'none' },
      cv: {
        type: 'time_series_cv',
        enabled: true,
        include_cv_metrics: false,
        initial: 60,
        assess: 12,
        skip: 12,
        slices: 4,
        cumulative: true,
      },
      metrics: { primary: 'rmse', all: ['rmse', 'mae', 'rsq'] },
      execution: { n_jobs: 1, generate_shap: generateShap, random_seed: 1 },
    },
  });
  expect(run.ok(), await run.text()).toBeTruthy();
  const { job_id: jobId } = await run.json();
  let status = 'pending';
  for (let attempt = 0; attempt < 150; attempt += 1) {
    status = (await (await request.get(`/api/workflow/status/${jobId}`)).json()).status;
    if (['completed', 'completed_with_errors', 'failed', 'cancelled'].includes(status)) break;
    await new Promise((r) => setTimeout(r, 2000));
  }
  expect(status === 'completed' || status === 'completed_with_errors', status).toBeTruthy();
  return jobId as string;
}

function rmse(rows: Row[]): number {
  const sq = rows.map((r) => (Number(r.actuals) - Number(r.fitted)) ** 2);
  return Math.sqrt(sq.reduce((a, b) => a + b, 0) / sq.length);
}

/** x values of the Plotly chart whose title contains `title`. */
async function chartX(page: Page, title: string): Promise<unknown[] | null> {
  return page.evaluate((needle) => {
    const plots = Array.from(document.querySelectorAll('.js-plotly-plot')) as Array<
      HTMLElement & { layout?: { title?: { text?: string } | string }; data?: Array<{ x?: unknown[] }> }
    >;
    for (const gd of plots) {
      const t = gd.layout?.title;
      const text = typeof t === 'string' ? t : t?.text ?? '';
      if (text.includes(needle)) return (gd.data?.[0]?.x ?? []) as unknown[];
    }
    return null;
  }, title);
}

test.describe('Model Details for a country of a pooled model', () => {
  test('standard fit on panel data: pooled CV folds and the country own holdout', async ({ page }) => {
    test.setTimeout(300_000);
    const jobId = await runJob(page.request, 'standard', false);
    const results = await (await page.request.get(`/api/results/${jobId}`)).json();
    const outputs = (results.outputs as Row[]).filter((o) => o.model_id === 'formula_1_linear_reg');
    const denmarkTest = outputs.filter((o) => o.group === 'Denmark' && o.split === 'test');
    const allTest = outputs.filter((o) => o.split === 'test');
    expect(denmarkTest.length).toBeGreaterThan(0);
    const denmarkRmse = rmse(denmarkTest).toFixed(2);
    const pooledRmse = rmse(allTest).toFixed(2);
    expect(denmarkRmse).not.toBe(pooledRmse);

    await openModelDetails(page, jobId);
    await modelSelect(page).selectOption('formula_1_linear_reg::Denmark');

    const metrics = cardTitled(page, 'Performance Metrics');
    await expect(metrics.getByText(denmarkRmse, { exact: true })).toBeVisible();
    await expect(metrics.getByText(pooledRmse, { exact: true })).toHaveCount(0);
    await expect(metrics.getByText('Train: 0.00')).toHaveCount(0);
    await expect(metrics.getByText('Train: —').first()).toBeVisible();

    await page.getByRole('button', { name: 'CV Folds', exact: true }).click();
    await expect(page.getByText(/per-fold validation RMSE across 4 folds/i)).toBeVisible({
      timeout: 30_000,
    });
    await expect(page.getByText('No cross-validation folds for this model')).toHaveCount(0);
    await expect(page.getByText(/Denmark has no folds of its own/)).toBeVisible();
    await expect
      .poll(async () => (await chartX(page, 'Per-Fold Validation RMSE')).map((x) => String(x).split('<br>')[0]), {
        timeout: 15_000,
      })
      .toEqual(['Fold 1', 'Fold 2', 'Fold 3', 'Fold 4']);
    // Each fold label carries the dates of its assessment rows.
    for (const label of await chartX(page, 'Per-Fold Validation RMSE')) {
      expect(String(label)).toMatch(/^Fold \d<br>\d{4}-\d{2}-\d{2} to \d{4}-\d{2}-\d{2}$/);
    }
  });

  test('global fit: each country is explained by its own test rows', async ({ page }) => {
    test.setTimeout(300_000);
    const jobId = await runJob(page.request, 'global', true);
    const probe = await page.request.post('/api/interpret/shap/observations', {
      data: { workflow_id: jobId, model_id: 'formula_1_linear_reg', group: 'Algeria' },
    });
    if (probe.status() === 404) {
      const detail = String((await probe.json()).detail ?? '');
      test.skip(/shap package is not installed/i.test(detail), detail);
    }
    expect(probe.ok(), await probe.text()).toBeTruthy();
    const algeria = (await probe.json()) as { pooled: boolean; observations: Array<{ date: string }> };
    const pooled = await (
      await page.request.post('/api/interpret/shap/observations', {
        data: { workflow_id: jobId, model_id: 'formula_1_linear_reg' },
      })
    ).json();
    const dates = algeria.observations.map((o) => o.date);
    expect(algeria.pooled).toBe(true);
    expect(new Set(dates).size).toBe(dates.length);
    expect(dates.length).toBeLessThan(pooled.observations.length);

    await openExplain(page, jobId);
    await modelSelect(page).selectOption('formula_1_linear_reg::Algeria');
    await page.getByRole('button', { name: 'SHAP', exact: true }).click();

    // The observation picker lists exactly the explained Algeria rows.
    const picker = page.getByText('Observation (by date)', { exact: true }).locator('xpath=..').locator('select');
    await expect(picker.locator('option')).toHaveCount(dates.length, { timeout: 30_000 });
    const labels = await picker.locator('option').evaluateAll((opts) => opts.map((o) => o.textContent));
    expect(labels).toEqual(dates.map((d) => d.slice(0, 10)));
    // Every SHAP card of the summary view says it shows the pooled model.
    for (const title of ['SHAP Feature Importance', 'SHAP Waterfall', 'SHAP Dependence']) {
      await expect(
        cardTitled(page, title).getByText('pooled · all groups', { exact: true }),
        `${title} has no pooled badge`,
      ).toBeVisible({ timeout: 30_000 });
    }
    // The waterfall's date is the first explained Algeria row's own date.
    await expect(cardTitled(page, 'SHAP Waterfall').getByText(dates[0].slice(0, 10))).toBeVisible();
    await expect(page.getByText(/Observation \d+ not found/)).toHaveCount(0);

    await page.getByRole('button', { name: 'Temporal', exact: true }).click();
    await expect(page.getByText(/Algeria's test rows with the pooled model/).first()).toBeVisible({
      timeout: 30_000,
    });
  });
});
