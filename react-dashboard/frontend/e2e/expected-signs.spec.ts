import { mkdirSync } from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { test, expect } from '@playwright/test';
import { goToBuild, openPredictionAdjustments, openSectionPanel, uploadCsv } from './helpers';

const FIXTURE = path.join(path.dirname(fileURLToPath(import.meta.url)), 'fixtures', 'sign_positive.csv');

/**
 * R11: declaring a decreasing sign on a positive slope surfaces a violation
 * on Model Details after the fit.
 */
test.describe('E2E-EXPECTED-SIGNS', () => {
  test('a contradicted sign warns on model details', async ({ page }) => {
    test.setTimeout(180_000);
    await uploadCsv(page, FIXTURE);
    // y is the outcome (the upload now picks it by name; selecting it keeps
    // the test explicit), so x is the predictor whose sign we contradict.
    await page.getByLabel('Target variable (required)').selectOption('y');
    await goToBuild(page);
    await openSectionPanel(page, 'model');
    await openPredictionAdjustments(page);

    const editor = page.getByTestId('expected-signs-editor');
    await expect(editor).toBeVisible({ timeout: 30_000 });
    await editor.getByLabel('x').selectOption('-1');

    const fileId = await page.evaluate(() => {
      const raw = localStorage.getItem('workflow-storage');
      if (!raw) return null;
      const parsed = JSON.parse(raw);
      return parsed?.state?.dataConfig?.selectedFileId ?? null;
    });
    expect(fileId).toBeTruthy();

    const run = await page.request.post('/api/workflow/run', {
      data: {
        data_file_id: fileId,
        column_roles: { target: 'y', predictors: ['x'] },
        split_config: { type: 'initial_split', prop: 0.75 },
        recipes: [{ name: 'base', formula: 'y ~ .', steps: [] }],
        models: [
          { name: 'Linear Regression', model_type: 'linear_reg', engine: 'sklearn', params: {} },
        ],
        workflow_set: { mode: 'cross', fit_mode: 'standard' },
        tuning: { method: 'none' },
        cv: { type: 'vfold_cv', v: 2, enabled: false },
        metrics: { primary: 'rmse', all: ['rmse'] },
        execution: { n_jobs: 1, generate_shap: false, random_seed: 1 },
        expected_signs: { x: -1 },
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
        name: 'Sign check',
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

    await page.goto('/dashboard/details');
    const skip = page.getByRole('button', { name: /skip tour/i });
    if (await skip.isVisible({ timeout: 1_500 }).catch(() => false)) {
      await skip.click();
    }

    await expect(page.getByTestId('sign-violation-banner')).toContainText('x', { timeout: 30_000 });

    const artifactDir = path.join(process.cwd(), 'e2e', 'artifacts');
    mkdirSync(artifactDir, { recursive: true });
    await page.screenshot({
      path: path.join(artifactDir, 'expected-signs.png'),
      fullPage: true,
    });
  });
});
