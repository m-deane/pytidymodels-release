import { mkdirSync, mkdtempSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import path from 'node:path';
import { test, expect } from '@playwright/test';
import { FIXTURES, uploadCsv } from './helpers';

/**
 * R23: a sample series is fitted, then the forecast tab sends modeltime
 * coverage (conf_interval) and renders the returned interval.
 */
test.describe('E2E-FORECAST-ARGS', () => {
  test('coverage control forecasts the uploaded series', async ({ page }) => {
    test.setTimeout(180_000);
    await uploadCsv(page, FIXTURES.miniTs);
    const fileId = await page.evaluate(() => {
      const raw = localStorage.getItem('workflow-storage');
      if (!raw) return null;
      const parsed = JSON.parse(raw);
      return parsed?.state?.dataConfig?.selectedFileId ?? parsed?.dataConfig?.selectedFileId ?? null;
    });
    expect(fileId).toBeTruthy();

    const run = await page.request.post('/api/workflow/run', {
      data: {
        data_file_id: fileId,
        column_roles: { target: 'y', date: 'date', predictors: ['x1'] },
        split_config: { type: 'initial_time_split', prop: 0.8 },
        recipes: [{ name: 'base', formula: 'y ~ .', steps: [] }],
        models: [
          { name: 'Linear Regression', model_type: 'linear_reg', engine: 'sklearn', params: {} },
        ],
        workflow_set: { mode: 'cross', fit_mode: 'standard' },
        tuning: { method: 'none' },
        cv: { type: 'vfold_cv', v: 2, enabled: false },
        metrics: { primary: 'rmse', all: ['rmse'] },
        execution: { n_jobs: 1, generate_shap: false, random_seed: 1 },
      },
    });
    expect(run.ok(), await run.text()).toBeTruthy();
    const { job_id: jobId } = await run.json();

    let status = 'pending';
    for (let attempt = 0; attempt < 60; attempt += 1) {
      const poll = await page.request.get(`/api/workflow/status/${jobId}`);
      const body = await poll.json();
      status = body.status;
      if (status === 'completed' || status === 'completed_with_errors' || status === 'failed') {
        break;
      }
      await page.waitForTimeout(2000);
    }
    expect(status === 'completed' || status === 'completed_with_errors', status).toBeTruthy();

    await page.evaluate((id) => {
      const key = 'workflow-storage';
      const existing = localStorage.getItem(key);
      const parsed = existing ? JSON.parse(existing) : { state: {}, version: 0 };
      const entry = {
        id,
        name: 'Mini series',
        timestamp: new Date().toISOString(),
        status: 'completed',
        duration: 1,
        numWorkflows: 1,
        numModels: 1,
        recipes: ['base'],
        models: ['linear_reg'],
        tuningMethod: 'none',
      };
      parsed.state = {
        ...(parsed.state || {}),
        workflowHistory: [entry, ...((parsed.state && parsed.state.workflowHistory) || [])],
      };
      localStorage.setItem(key, JSON.stringify(parsed));
      localStorage.removeItem('results-storage');
    }, jobId);

    await page.goto('/dashboard/forecast');
    const skip = page.getByRole('button', { name: /skip tour/i });
    if (await skip.isVisible({ timeout: 1_500 }).catch(() => false)) {
      await skip.click();
    }

    await expect(page.getByLabel('Interval coverage')).toBeVisible({ timeout: 30_000 });
    await page.getByLabel('Interval coverage').selectOption('0.9');
    await page.getByLabel('Horizon (steps)').fill('3');
    // linear_reg on y ~ . needs the exogenous column for every future step.
    await page.getByLabel('Future predictors (CSV)').setInputFiles({
      name: 'future.csv',
      mimeType: 'text/csv',
      buffer: Buffer.from('date,x1\n2024-02-10,1.1\n2024-02-11,1.2\n2024-02-12,1.3\n'),
    });
    await expect(page.getByText(/future\.csv/)).toBeVisible();
    // The preview under the input counts the steps before any forecast exists;
    // the result's own horizon chip appears only with a returned forecast.
    await expect(page.getByTestId('forecast-step-preview')).toHaveText('3 steps');
    await expect(page.getByTestId('forecast-result-horizon')).toHaveCount(0);
    await page.getByRole('button', { name: 'Generate Forecast' }).click();
    await expect(page.getByTestId('forecast-coverage')).toContainText('90%', { timeout: 60_000 });
    await expect(page.getByTestId('forecast-result-horizon')).toHaveText('Horizon: 3 steps');

    const artifactDir = path.join(process.cwd(), 'e2e', 'artifacts');
    mkdirSync(artifactDir, { recursive: true });
    await page.screenshot({
      path: path.join(artifactDir, 'forecast-args.png'),
      fullPage: true,
    });
  });

  test('a one-year phrase on a daily series ending 2020-12-31 forecasts 365 steps', async ({ page }) => {
    test.setTimeout(180_000);
    const rows = ['date,x,y'];
    let row = 0;
    for (let t = Date.UTC(2020, 0, 1); t <= Date.UTC(2021, 0, 7); t += 86400000) {
      const iso = new Date(t).toISOString().slice(0, 10);
      rows.push(`${iso},${row},${row * 0.5}`);
      row += 1;
    }
    const dir = mkdtempSync(path.join(tmpdir(), 'forecast-year-'));
    const csvPath = path.join(dir, 'daily_2020.csv');
    writeFileSync(csvPath, rows.join('\n'), 'utf8');

    await uploadCsv(page, csvPath);
    const fileId = await page.evaluate(() => {
      const raw = localStorage.getItem('workflow-storage');
      if (!raw) return null;
      const parsed = JSON.parse(raw);
      return parsed?.state?.dataConfig?.selectedFileId ?? parsed?.dataConfig?.selectedFileId ?? null;
    });
    expect(fileId).toBeTruthy();

    const run = await page.request.post('/api/workflow/run', {
      data: {
        data_file_id: fileId,
        column_roles: { target: 'y', date: 'date', predictors: ['x'] },
        split_config: {
          type: 'initial_time_split',
          train_start: '2020-01-01',
          train_end: '2020-12-31',
          test_start: '2021-01-01',
          test_end: '2021-01-07',
        },
        recipes: [{ name: 'base', formula: 'y ~ x', steps: [] }],
        models: [
          { name: 'Linear Regression', model_type: 'linear_reg', engine: 'sklearn', params: {} },
        ],
        workflow_set: { mode: 'cross', fit_mode: 'standard' },
        tuning: { method: 'none' },
        cv: { type: 'vfold_cv', v: 2, enabled: false },
        metrics: { primary: 'rmse', all: ['rmse'] },
        execution: { n_jobs: 1, generate_shap: false, random_seed: 1 },
      },
    });
    expect(run.ok(), await run.text()).toBeTruthy();
    const { job_id: jobId } = await run.json();

    let status = 'pending';
    for (let attempt = 0; attempt < 60; attempt += 1) {
      const poll = await page.request.get(`/api/workflow/status/${jobId}`);
      const body = await poll.json();
      status = body.status;
      if (status === 'completed' || status === 'completed_with_errors' || status === 'failed') {
        break;
      }
      await page.waitForTimeout(2000);
    }
    expect(status === 'completed' || status === 'completed_with_errors', status).toBeTruthy();

    await page.evaluate((id) => {
      const key = 'workflow-storage';
      const existing = localStorage.getItem(key);
      const parsed = existing ? JSON.parse(existing) : { state: {}, version: 0 };
      const entry = {
        id,
        name: 'Daily 2020 series',
        timestamp: new Date().toISOString(),
        status: 'completed',
        duration: 1,
        numWorkflows: 1,
        numModels: 1,
        recipes: ['base'],
        models: ['linear_reg'],
        tuningMethod: 'none',
      };
      parsed.state = {
        ...(parsed.state || {}),
        workflowHistory: [entry, ...((parsed.state && parsed.state.workflowHistory) || [])],
      };
      localStorage.setItem(key, JSON.stringify(parsed));
      localStorage.removeItem('results-storage');
    }, jobId);

    await page.goto('/dashboard/forecast');
    const skip = page.getByRole('button', { name: /skip tour/i });
    if (await skip.isVisible({ timeout: 1_500 }).catch(() => false)) {
      await skip.click();
    }

    await expect(page.getByLabel('Horizon (steps)')).toBeVisible({ timeout: 30_000 });
    await page.getByLabel('Horizon (steps)').fill('1 year');
    await expect(page.getByTestId('forecast-step-preview')).toContainText('365 steps', {
      timeout: 30_000,
    });
    await page.getByLabel('Interval coverage').selectOption('0.95');
    await page.getByLabel('Interval method').selectOption('conformal_split');
    const future = ['date,x'];
    const futureStart = Date.UTC(2021, 0, 1);
    for (let i = 0; i < 365; i += 1) {
      const iso = new Date(futureStart + i * 86400000).toISOString().slice(0, 10);
      future.push(`${iso},${366 + i}`);
    }
    await page.getByLabel('Future predictors (CSV)').setInputFiles({
      name: 'future.csv',
      mimeType: 'text/csv',
      buffer: Buffer.from(future.join('\n')),
    });
    await expect(page.getByText(/future\.csv/)).toBeVisible();

    const generated = page.waitForResponse(
      (response) =>
        response.url().includes('/api/forecast/generate') && response.request().method() === 'POST',
    );
    await page.getByRole('button', { name: 'Generate Forecast' }).click();
    const response = await generated;
    expect(response.ok(), await response.text()).toBeTruthy();
    expect(response.request().postDataJSON()).toMatchObject({
      h: '1 year',
      conf_interval: 0.95,
      conf_method: 'conformal_split',
    });
    const body = await response.json();
    expect(body.horizon).toBe(365);
    expect(body.predictions).toHaveLength(365);
    expect(body.lower).toHaveLength(365);
    expect(body.upper).toHaveLength(365);
    expect(String(body.dates[0])).toContain('2021-01-01');
    expect(String(body.dates[364])).toContain('2021-12-31');
    await expect(page.getByTestId('forecast-intervals')).toContainText('Available', {
      timeout: 30_000,
    });

    const artifactDir = path.join(process.cwd(), 'e2e', 'artifacts');
    mkdirSync(artifactDir, { recursive: true });
    await page.screenshot({
      path: path.join(artifactDir, 'forecast-year.png'),
      fullPage: true,
    });
  });
});
