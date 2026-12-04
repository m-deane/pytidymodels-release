import { mkdirSync, readFileSync } from 'node:fs';
import path from 'node:path';
import { test, expect } from '@playwright/test';
import { FIXTURES, uploadCsv } from './helpers';

/**
 * R17: POST /api/export/sql and the SQL tab already ship. This flow downloads
 * the Python script and the scoring SELECT from the export section.
 */
test.describe('E2E-SQL-EXPORT', () => {
  test('export section downloads the Python script and the SQL query', async ({ page }) => {
    test.setTimeout(180_000);
    await uploadCsv(page, FIXTURES.tabular);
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
        column_roles: { target: 'y', predictors: ['x1'] },
        split_config: { type: 'initial_split', prop: 0.75 },
        recipes: [{ name: 'base', formula: 'y ~ x1', steps: [] }],
        models: [
          {
            name: 'Decision Tree',
            model_type: 'decision_tree',
            engine: 'sklearn',
            params: { tree_depth: 3 },
          },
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
        name: 'Tabular fit',
        timestamp: new Date().toISOString(),
        status: 'completed',
        duration: 1,
        numWorkflows: 1,
        numModels: 1,
        recipes: ['base'],
        models: ['decision_tree'],
        tuningMethod: 'none',
      };
      parsed.state = {
        ...(parsed.state || {}),
        workflowHistory: [entry, ...((parsed.state && parsed.state.workflowHistory) || [])],
      };
      localStorage.setItem(key, JSON.stringify(parsed));
      localStorage.removeItem('results-storage');
    }, jobId);

    const hydrated = page.waitForResponse(
      (response) => response.url().includes(`/api/results/${jobId}/stats`) && response.ok(),
    );
    await page.goto('/workflow/build');
    await hydrated;
    const skip = page.getByRole('button', { name: /skip tour/i });
    if (await skip.isVisible({ timeout: 1_500 }).catch(() => false)) {
      await skip.click();
    }

    const exportToggle = page.getByRole('button', { name: /export options/i });
    await expect(exportToggle).toBeVisible({ timeout: 30_000 });
    if ((await exportToggle.getAttribute('aria-expanded')) !== 'true') {
      await exportToggle.click();
    }
    await page.getByText('Export code', { exact: true }).click();

    const pythonDownload = page.waitForEvent('download');
    await page.getByRole('button', { name: 'Download Python script' }).click();
    const pythonFile = await pythonDownload;
    const pythonPath = await pythonFile.path();
    expect(pythonPath).toBeTruthy();
    expect(readFileSync(pythonPath as string, 'utf8')).toContain('py_workflows');
    expect(pythonFile.suggestedFilename()).toMatch(/_workflow\.py$/);

    await page.getByRole('tab', { name: 'SQL' }).click();
    await expect(page.getByTestId('sql-support')).toContainText('step_log');
    await expect(page.getByTestId('sql-support')).toContainText('decision_tree');
    const sqlResponse = page.waitForResponse(
      (response) => response.url().includes('/api/export/sql') && response.request().method() === 'POST',
    );
    await page.getByRole('button', { name: 'Load SQL', exact: true }).click();
    const response = await sqlResponse;
    expect(response.ok(), await response.text().catch(() => '')).toBeTruthy();
    await expect(page.locator('pre')).toContainText('SELECT');

    const sqlDownload = page.waitForEvent('download');
    await page.getByRole('button', { name: 'Download SQL' }).click();
    const sqlFile = await sqlDownload;
    const sqlPath = await sqlFile.path();
    expect(sqlPath).toBeTruthy();
    const sql = readFileSync(sqlPath as string, 'utf8');
    expect(sql.startsWith('SELECT')).toBeTruthy();
    expect(sql).toContain('CASE WHEN');
    expect(sql).toContain('AS ".pred"');
    expect(sqlFile.suggestedFilename()).toMatch(/_scoring\.sql$/);

    const artifactDir = path.join(process.cwd(), 'e2e', 'artifacts');
    mkdirSync(artifactDir, { recursive: true });
    await page.screenshot({
      path: path.join(artifactDir, 'sql-export.png'),
      fullPage: true,
    });
  });
});
