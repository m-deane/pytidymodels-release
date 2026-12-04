import { readFileSync } from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { expect, test, type APIRequestContext, type Page } from '@playwright/test';

/**
 * FC1: "Generate forecast does not work -> columns not found in data at run time".
 *
 * A model with exogenous predictors cannot forecast from a horizon alone. The
 * Forecast tab has a dedicated "This model needs future predictor values"
 * panel for that case, fed by the backend's exogenous-predictor 422. Today the
 * backend check never fires, so the user gets the library's raw
 * "Required base columns missing from new_data" text in a red error instead.
 *
 * Real repo data: `_md/__data/preem.csv` (monthly, values untouched). The last
 * 12 rows are held back from training and uploaded as the real future
 * predictor rows.
 */

const HERE = path.dirname(fileURLToPath(import.meta.url));
const PREEM = path.resolve(HERE, '../../../../../_md/__data/preem.csv');
const PREDICTORS = [
  'mean_med_diesel_crack_input1_trade_month_lag2',
  'mean_nwe_hsfo_crack_trade_month_lag1',
  'mean_nwe_lsfo_crack_trade_month',
  'mean_sing_vlsfo_crack_trade_month_lag3',
  'new_sweet_sr_margin',
];
const HOLDOUT = 12;

function preemLines(): string[] {
  return readFileSync(PREEM, 'utf8').replace(/^\uFEFF/, '').trim().split(/\r?\n/);
}

function trainingCsv(): Buffer {
  const lines = preemLines();
  return Buffer.from(`${lines.slice(0, lines.length - HOLDOUT).join('\n')}\n`, 'utf8');
}

/** The held-back rows: date plus the model's predictors, as a user would upload them. */
function futurePredictorsCsv(): Buffer {
  const lines = preemLines();
  const header = lines[0].split(',');
  const keep = ['date', ...PREDICTORS].map((name) => header.indexOf(name));
  const pick = (line: string) => {
    const cells = line.split(',');
    return keep.map((i) => cells[i]).join(',');
  };
  const rows = lines.slice(lines.length - HOLDOUT).map(pick);
  return Buffer.from(`${[pick(lines[0]), ...rows].join('\n')}\n`, 'utf8');
}

async function runExogJob(request: APIRequestContext): Promise<string> {
  const upload = await request.post('/api/data/upload', {
    multipart: { file: { name: 'preem_train.csv', mimeType: 'text/csv', buffer: trainingCsv() } },
  });
  expect(upload.ok(), await upload.text()).toBeTruthy();
  const { file_id: fileId } = await upload.json();

  const run = await request.post('/api/workflow/run', {
    data: {
      data_file_id: fileId,
      column_roles: { target: 'target', date: 'date', predictors: PREDICTORS },
      split_config: { type: 'initial_time_split', prop: 0.8 },
      recipes: [{ name: 'base', formula: `target ~ ${PREDICTORS.join(' + ')}`, steps: [] }],
      models: [{ name: 'Linear Regression', model_type: 'linear_reg', engine: 'sklearn', params: {} }],
      workflow_set: { mode: 'cross', fit_mode: 'standard' },
      tuning: { method: 'none' },
      cv: { type: 'time_series_cv', enabled: false, initial: 30, assess: 6 },
      metrics: { primary: 'rmse', all: ['rmse', 'mae'] },
      execution: { n_jobs: 1, generate_shap: false, random_seed: 1 },
    },
  });
  expect(run.ok(), await run.text()).toBeTruthy();
  const { job_id: jobId } = await run.json();

  let status = 'pending';
  for (let attempt = 0; attempt < 120; attempt += 1) {
    const poll = await request.get(`/api/workflow/status/${jobId}`);
    status = (await poll.json()).status;
    if (['completed', 'completed_with_errors', 'failed', 'cancelled'].includes(status)) break;
    await new Promise((r) => setTimeout(r, 1000));
  }
  expect(status, `workflow run ended ${status}`).toBe('completed');
  return jobId as string;
}

/** Open the Forecast tab on `jobId` as the only run in history. */
async function openForecastTab(page: Page, jobId: string): Promise<void> {
  await page.addInitScript((id) => {
    if (sessionStorage.getItem('__fc1_seeded')) return;
    sessionStorage.setItem('__fc1_seeded', '1');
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
              numWorkflows: 1,
              numModels: 1,
              recipes: ['base'],
              models: ['linear_reg'],
              tuningMethod: 'none',
            },
          ],
        },
        version: 0,
      }),
    );
    localStorage.removeItem('results-storage');
  }, jobId);
  await page.goto('/dashboard/forecast');
  const skip = page.getByRole('button', { name: /skip tour/i });
  if (await skip.isVisible({ timeout: 2_000 }).catch(() => false)) await skip.click();
  await expect(page.getByRole('button', { name: 'Generate Forecast' })).toBeVisible({ timeout: 60_000 });
}

test('a horizon-only forecast of a predictor model shows the exogenous-predictor guidance', async ({
  page,
  request,
}, testInfo) => {
  const jobId = await runExogJob(request);
  await openForecastTab(page, jobId);

  await page.getByRole('button', { name: 'Generate Forecast' }).click();

  const alert = page.getByRole('alert').filter({ hasText: /./ }).first();
  await expect(alert).toBeVisible({ timeout: 60_000 });
  await page.screenshot({
    path: testInfo.outputPath('fc1-forecast-no-future-predictors.png'),
    fullPage: true,
  });
  const text = (await alert.innerText()).trim();
  expect(text, 'raw library column error reached the user').not.toMatch(
    /Required base columns|not found in data|apply_at_inference/i,
  );
  await expect(alert).toContainText('This model needs future predictor values');
  for (const name of PREDICTORS) {
    await expect(alert, `guidance should name ${name}`).toContainText(name);
  }

  // Uploading the real held-back predictor rows must still produce the forecast.
  await page.locator('#forecast-new-data').setInputFiles({
    name: 'preem_future_predictors.csv',
    mimeType: 'text/csv',
    buffer: futurePredictorsCsv(),
  });
  // The file is read asynchronously; generate only once its rows are loaded.
  await expect(page.getByText(`preem_future_predictors.csv · ${HOLDOUT} rows`)).toBeVisible();
  await page.getByRole('button', { name: 'Generate Forecast' }).click();
  // The result's own horizon chip: the horizon preview under the input reads
  // "12 steps" with or without a forecast, so the text alone proves nothing.
  await expect(page.getByTestId('forecast-result-horizon')).toContainText(`${HOLDOUT} steps`, {
    timeout: 60_000,
  });
  await expect(page.getByText('This model needs future predictor values')).toHaveCount(0);
});
