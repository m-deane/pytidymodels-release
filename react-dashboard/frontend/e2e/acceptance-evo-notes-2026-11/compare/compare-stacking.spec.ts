import { expect, test } from '@playwright/test';
import { openComparison, runStandardRefinery } from './compareRun';

/**
 * K8: "Create Stack" on the Stacking sub-tab must blend the run's fitted
 * models and show their weights. Real run: refinery_margins.csv (Algeria),
 * linear_reg + rand_forest, standard fit.
 */
test.describe('compare stacking', () => {
  let jobId = '';

  test.beforeAll(async ({ request }) => {
    test.setTimeout(400_000);
    jobId = await runStandardRefinery(request);
  });

  test('K8 create stack shows member weights for the fitted models', async ({ page }) => {
    test.setTimeout(240_000);
    await openComparison(page, jobId);
    await page.getByRole('button', { name: 'Stacking', exact: true }).click();
    const stacking = page.getByTestId('stacking-panel');
    const create = stacking.getByRole('button', { name: /Create Stack/ });
    await create.click();
    // Wait for the request round-trip to finish, whatever its outcome.
    await expect(create).toBeEnabled({ timeout: 180_000 });
    await expect(stacking.getByText('Creating stacked ensemble...')).toHaveCount(0);

    await expect(stacking.getByText('Stacking Not Available for This Run')).toHaveCount(0);
    await expect(stacking.getByText('Member Weights', { exact: true })).toBeVisible();
    // One weight row per fitted workflow of the run.
    for (const wf of ['formula_1_linear_reg', 'formula_1_rand_forest']) {
      await expect(stacking.getByTitle(new RegExp(wf)).first()).toBeVisible();
    }
  });
});
