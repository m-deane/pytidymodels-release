import { test, expect } from '@playwright/test';
import { FIXTURES, uploadCsv } from './helpers';

/**
 * R12: the What-If panel can name a permutation group and run it.
 */
test.describe('E2E-GROUPED-IMPORTANCE', () => {
  test('creates a price group and shows it as a group row', async ({ page }) => {
    test.setTimeout(180_000);
    await uploadCsv(page, FIXTURES.priceFamily);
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
        column_roles: { target: 'y', date: 'date', predictors: ['price', 'price_lag1'] },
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
        name: 'Price family',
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
        importanceGroups: [],
      };
      localStorage.setItem(key, JSON.stringify(parsed));
      localStorage.removeItem('results-storage');
    }, jobId);

    await page.goto('/dashboard/whatif');
    const skip = page.getByRole('button', { name: /skip tour/i });
    if (await skip.isVisible({ timeout: 1_500 }).catch(() => false)) {
      await skip.click();
    }

    await page.getByRole('combobox', { name: 'Select sensitivity method' }).selectOption('pfi');
    await page.getByRole('textbox', { name: 'Importance group name' }).fill('price');
    await page.getByRole('checkbox', { name: 'Include price in group' }).check();
    await page.getByRole('checkbox', { name: 'Include price_lag1 in group' }).check();
    await page.getByRole('button', { name: 'Add importance group' }).click();
    await expect(page.locator('[data-group-name="price"]')).toBeVisible();

    await page.getByRole('button', { name: 'Run sensitivity' }).click();
    const groupRow = page.locator('tr[data-kind="group"]');
    await expect(groupRow).toBeVisible({ timeout: 120_000 });
    await expect(groupRow).toContainText('price');
    await expect(groupRow).toContainText('group');
  });
});
