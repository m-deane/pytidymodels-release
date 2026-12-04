import { test, expect } from '@playwright/test';
import { openModelDetails, runRefineryJob } from './modelsRun';

/**
 * M1: "Filters and options at the top".
 *
 * The top card is titled "Filters & Options" but holds only the four filters.
 * The plot options (Plot Aggregation, Split) sit in the right column under the
 * Model Information / Model Formula cards, below the first screen at 1440x900.
 * Done when those options render above the model content, in the top block.
 */
test.describe('models M1 options at the top', () => {
  test('plot aggregation and split controls sit above the model cards', async ({ page }) => {
    test.setTimeout(180_000);
    await page.setViewportSize({ width: 1440, height: 900 });
    const jobId = await runRefineryJob(page.request, { countries: ['Algeria'], fitMode: 'standard' });
    await openModelDetails(page, jobId);

    const modelInfo = page.getByText('Model Information', { exact: true }).first();
    const aggregation = page.getByText(/^Plot Aggregation:?$/).filter({ visible: true }).first();
    const split = page.getByText(/^Split:?$/).filter({ visible: true }).first();
    await expect(modelInfo).toBeVisible();
    await expect(aggregation).toBeVisible();
    await expect(split).toBeVisible();

    const infoTop = (await modelInfo.boundingBox())!.y;
    const aggTop = (await aggregation.boundingBox())!.y;
    const splitTop = (await split.boundingBox())!.y;
    expect(aggTop, 'Plot Aggregation renders below the Model Information card').toBeLessThan(infoTop);
    expect(splitTop, 'Split renders below the Model Information card').toBeLessThan(infoTop);
  });
});
