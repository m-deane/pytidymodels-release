/**
 * Fit a fixture series, generate a horizon forecast, then rank the leaderboard
 * with a user-defined target desirability.
 *
 * Fixture: e2e/fixtures/mini_ts.csv (date, x1, y). Two naive models so the
 * formula has no exogenous predictor and a horizon-only forecast can run.
 */
import { readFileSync } from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { expect, test } from '@playwright/test';
import { openDashboard, runJob, uploadCsv } from './acceptance-evo-notes-2026-11/compare/compareRun';

const HERE = path.dirname(fileURLToPath(import.meta.url));

test('fit, forecast, then rank the leaderboard with a custom desirability', async ({ page, request }) => {
  test.setTimeout(180_000);
  const csv = readFileSync(path.join(HERE, 'fixtures/mini_ts.csv'));
  const fileId = await uploadCsv(request, 'mini_ts.csv', csv);
  const jobId = await runJob(request, {
    fileId,
    roles: { target: 'y', date: 'date', predictors: [] },
    formula: 'y ~ 1',
    fitMode: 'standard',
    models: [
      { name: 'Naive', model_type: 'naive_reg', engine: 'parsnip', params: { strategy: 'naive' } },
      { name: 'Drift', model_type: 'naive_reg', engine: 'parsnip', params: { strategy: 'drift' } },
    ],
  });

  await openDashboard(page, jobId, '/dashboard/forecast');
  await page.getByRole('button', { name: 'Generate Forecast' }).click();
  await expect(page.getByTestId('forecast-result-horizon')).toBeVisible({ timeout: 60_000 });

  await openDashboard(page, jobId, '/dashboard/comparison');
  await expect(page.getByRole('heading', { name: 'Model Leaderboard' })).toBeVisible({ timeout: 60_000 });

  await page.getByRole('button', { name: 'Desirability', exact: true }).click();
  await expect(page.getByTestId('desirability-editor')).toBeVisible();
  await expect(page.getByRole('columnheader', { name: 'Desirability' })).toBeVisible();

  const mae = page.getByRole('checkbox', { name: 'MAE included' });
  if (await mae.isVisible()) await mae.uncheck();
  const r2 = page.getByRole('checkbox', { name: 'R² included' });
  if (await r2.isVisible()) await r2.uncheck();
  await page.getByRole('combobox', { name: 'RMSE goal' }).selectOption('target');

  await expect(page.getByTestId('desirability-rank-note')).toContainText(/browser/i);
  await expect(page.getByRole('columnheader', { name: 'Desirability' })).toBeVisible();
  await expect(page.locator('.rank-table tbody tr').first()).toContainText(/\d+\.\d{3}/);
});