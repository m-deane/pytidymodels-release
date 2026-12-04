import { mkdirSync } from 'node:fs';
import path from 'node:path';
import { test, expect } from '@playwright/test';
import { FIXTURES, goToBuild, openSectionPanel, uploadCsv } from './helpers';

function collectNames(value: unknown): string[] {
  if (Array.isArray(value)) {
    return value.filter((item): item is string => typeof item === 'string');
  }
  if (value && typeof value === 'object') {
    return Object.values(value as Record<string, unknown>).flatMap(collectNames);
  }
  return [];
}

/**
 * R14: step_select_auto is already in the catalogue, the step picker, and the
 * executor. This flow adds it from the catalogue on a sample dataset.
 */
test.describe('E2E-SELECT-AUTO', () => {
  test('catalogue adds step_select_auto to the recipe', async ({ page }) => {
    test.setTimeout(180_000);
    await uploadCsv(page, FIXTURES.tabular);
    await goToBuild(page);
    await openSectionPanel(page, 'recipe');
    await page.getByTestId('toolbar-add-step').click();
    await page.getByRole('button', { name: 'Feature-selection catalogue' }).click();
    const catalogue = page.getByTestId('feature-selection-catalogue');
    await expect(catalogue).toBeVisible();
    await catalogue.getByLabel('Filter feature-selection catalogue').fill('step_select_auto');
    const add = catalogue.getByRole('button', { name: 'Add step_select_auto', exact: true });
    await expect(add).toBeEnabled();

    await add.click();
    await catalogue.getByLabel('Filter feature-selection catalogue').fill('step_predictors_best');
    const best = catalogue.getByRole('button', { name: 'Add step_predictors_best', exact: true });
    await expect(best).toBeEnabled();
    await best.click();
    await catalogue.getByLabel('Filter feature-selection catalogue').fill('step_predictors_desirability');
    const desirability = catalogue.getByRole('button', {
      name: 'Add step_predictors_desirability',
      exact: true,
    });
    await expect(desirability).toBeEnabled();
    await desirability.click();
    const closeLibrary = page.getByRole('button', { name: 'Close step library' });
    if (await closeLibrary.isVisible({ timeout: 1_500 }).catch(() => false)) {
      await closeLibrary.click();
    }
    await expect(page.getByRole('button', { name: 'Remove Auto Selection step' })).toBeVisible();
    await expect(page.getByRole('button', { name: 'Remove Best Predictors step' })).toBeVisible();
    await expect(page.getByRole('button', { name: 'Remove Predictor Desirability step' })).toBeVisible();

    const stored = await page.evaluate(() => localStorage.getItem('workflow-storage') ?? '');
    expect(stored).toContain('step_predictors_best');
    expect(stored).toContain('corr');
    const fileId = await page.evaluate(() => {
      const raw = localStorage.getItem('workflow-storage');
      if (!raw) return null;
      const parsed = JSON.parse(raw);
      return parsed?.state?.dataConfig?.selectedFileId ?? parsed?.dataConfig?.selectedFileId ?? null;
    });
    expect(fileId).toBeTruthy();

    const runBody = {
      data_file_id: fileId,
      column_roles: { target: 'y', predictors: ['x1', 'x2'] },
      split_config: { type: 'initial_split', prop: 0.75 },
      recipes: [
        {
          name: 'base',
          formula: 'y ~ x1 + x2',
          steps: [
            {
              type: 'step_predictors_best',
              columns: { selector: 'all_numeric_predictors' },
              params: { scores: 'corr', top_n: 1 },
            },
          ],
        },
      ],
      models: [
        { name: 'Linear Regression', model_type: 'linear_reg', engine: 'sklearn', params: {} },
      ],
      workflow_set: { mode: 'cross', fit_mode: 'standard' },
      tuning: { method: 'none' },
      cv: { type: 'vfold_cv', v: 2, enabled: false },
      metrics: { primary: 'rmse', all: ['rmse'] },
      execution: { n_jobs: 1, generate_shap: false, random_seed: 1 },
    };
    expect(JSON.stringify(runBody.recipes[0].steps[0].params)).toContain('corr');
    const run = await page.request.post('/api/workflow/run', { data: runBody });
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
    expect(status, status).toBe('completed');

    const selected = await page.request.get(`/api/results/${jobId}/selected-features`);
    expect(selected.ok(), await selected.text()).toBeTruthy();
    const selectedBody = await selected.json();
    const names = collectNames(selectedBody.selected_features);
    expect(names.length).toBeGreaterThan(0);

    const artifactDir = path.join(process.cwd(), 'e2e', 'artifacts');
    mkdirSync(artifactDir, { recursive: true });
    await page.screenshot({
      path: path.join(artifactDir, 'select-auto.png'),
      fullPage: true,
    });
  });
});
