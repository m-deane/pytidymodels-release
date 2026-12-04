import { test, expect } from '@playwright/test';
import { openModelDetails, runRefineryJob } from './modelsRun';

/**
 * M4: "CV folds visual never loads".
 *
 * A single-series fit with walk-forward validation switched on persists four
 * genuine per-fold RMSE values, yet the CV Folds view says "No cross-validation
 * folds for this model" and tells the user to enable walk-forward validation.
 */
test.describe('models M4 CV folds view', () => {
  test('walk-forward folds of a single-series fit are drawn', async ({ page }) => {
    test.setTimeout(240_000);
    const jobId = await runRefineryJob(page.request, {
      countries: ['Algeria'],
      fitMode: 'standard',
      walkForwardCv: true,
    });

    await openModelDetails(page, jobId);
    await page.getByRole('button', { name: 'CV Folds', exact: true }).click();

    await expect(page.getByText(/per-fold validation RMSE across 4 folds/i)).toBeVisible({
      timeout: 30_000,
    });
    await expect(page.getByText('No cross-validation folds for this model')).toHaveCount(0);
  });
});
