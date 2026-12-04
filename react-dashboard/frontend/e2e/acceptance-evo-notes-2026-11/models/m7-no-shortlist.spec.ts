import { test, expect } from '@playwright/test';
import { cardTitled, openModelDetails, runRefineryJob } from './modelsRun';

/**
 * M7: "Remove predictor shortlist functionality" (Model Details).
 *
 * Today both the Model Coefficients card and the Coefficients Table view carry
 * the shortlist bar ("Save shortlist", "Use in Formula Grid") and a select-row
 * toggle on every coefficient row. Done when neither surface offers them and
 * the coefficients themselves still render.
 */
test.describe('models M7 shortlist removed', () => {
  test('coefficient tables have no shortlist controls', async ({ page }) => {
    test.setTimeout(180_000);
    const jobId = await runRefineryJob(page.request, { countries: ['Algeria'], fitMode: 'standard' });
    await openModelDetails(page, jobId);

    const coefCard = cardTitled(page, 'Model Coefficients');
    await expect(coefCard.getByText('brent_cracking_nw_europe', { exact: true })).toBeVisible({ timeout: 30_000 });
    await expect(coefCard.getByRole('button', { name: /save shortlist/i })).toHaveCount(0);
    await expect(coefCard.getByRole('button', { name: /use in formula grid/i })).toHaveCount(0);
    await expect(coefCard.getByRole('button', { name: /^(de)?select (all )?rows?$/i })).toHaveCount(0);

    await page.getByRole('button', { name: 'Coefficients Table', exact: true }).click();
    // Both tables are now on screen; the view's table lists the predictors too.
    await expect(page.getByRole('cell', { name: 'wti', exact: true })).toHaveCount(2);
    await expect(page.getByRole('button', { name: /save shortlist/i })).toHaveCount(0);
    await expect(page.getByRole('button', { name: /use in formula grid/i })).toHaveCount(0);
    await expect(page.getByText(/save a shortlist for Formula Grid/i)).toHaveCount(0);
    await expect(page.getByRole('button', { name: /^(de)?select (all )?rows?$/i })).toHaveCount(0);
  });
});
