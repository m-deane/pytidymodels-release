import { spawnSync } from 'node:child_process';
import { copyFileSync } from 'node:fs';
import { test, expect, type Page, type TestInfo } from '@playwright/test';
import { PREEM_CSV, openBuilderWithPreem } from './builderSetup';

/**
 * W11: "Review + test live code preview."
 *
 * The preview's "Download Python script" hands the user a script that is meant
 * to reproduce the workflow with py-tidymodels. Each test downloads the script
 * for a workflow built in the UI on preem.csv and runs it, unedited, with the
 * project's Python next to a copy of the same CSV.
 *
 * Today neither script finishes:
 *   - one model: `final_fit.forecast(horizon=3)` raises "Required base columns
 *     missing from new_data" because the model has exogenous predictors;
 *   - two models: `WorkflowSet.from_cross(preprocessors=...)` raises TypeError
 *     (the parameter is `preproc`), and past that `fit_resamples(wf_set, ...)`
 *     and `results.show_best()` do not exist for a workflow set.
 *
 * Run with the virtual environment active and PYTHONPATH set to the checkout.
 */

const PYTHON = process.env.E2E_PYTHON || 'python';

async function downloadScript(page: Page, testInfo: TestInfo, name: string): Promise<string> {
  const show = page.getByRole('button', { name: 'Show live code preview' });
  if (await show.isVisible({ timeout: 2_000 }).catch(() => false)) await show.click();
  const button = page.getByRole('button', { name: 'Download Python script' });
  await expect(button).toBeVisible({ timeout: 15_000 });
  const [download] = await Promise.all([page.waitForEvent('download'), button.click()]);
  const target = testInfo.outputPath(name);
  await download.saveAs(target);
  return target;
}

function runScript(scriptPath: string, testInfo: TestInfo) {
  copyFileSync(PREEM_CSV, testInfo.outputPath('preem.csv'));
  const result = spawnSync(PYTHON, [scriptPath], {
    cwd: testInfo.outputPath(),
    encoding: 'utf8',
    timeout: 240_000,
    env: { ...process.env, OMP_NUM_THREADS: '2', MPLBACKEND: 'Agg' },
  });
  const tail = `${result.stdout ?? ''}\n${result.stderr ?? ''}`.trim().split('\n').slice(-12).join('\n');
  return { status: result.status, tail };
}

test.describe('builder W11 generated script', () => {
  test.use({ viewport: { width: 1440, height: 900 } });

  test('the script for the default one-model workflow runs to the end', async ({ page }, testInfo) => {
    test.setTimeout(420_000);
    await openBuilderWithPreem(page);

    const script = await downloadScript(page, testInfo, 'one_model.py');
    const { status, tail } = runScript(script, testInfo);
    expect(status, `python exited with ${status}:\n${tail}`).toBe(0);
    expect(tail).toContain('Saved');
  });

  test('the script for a two-model workflow runs to the end', async ({ page }, testInfo) => {
    test.setTimeout(420_000);
    await openBuilderWithPreem(page);
    await page.getByRole('button', { name: 'Quick add Random Forest' }).first().click();
    await expect
      .poll(() =>
        page.evaluate(() => {
          const state = JSON.parse(localStorage.getItem('workflow-storage') ?? '{}').state;
          return (state?.models ?? []).map((m: { type: string }) => m.type);
        }),
      )
      .toEqual(['linear_reg', 'rand_forest']);

    const script = await downloadScript(page, testInfo, 'two_models.py');
    const { status, tail } = runScript(script, testInfo);
    expect(status, `python exited with ${status}:\n${tail}`).toBe(0);
    expect(tail).toContain('Saved');
  });
});
