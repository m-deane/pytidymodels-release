import { test, expect, type Locator } from '@playwright/test';
import { REFINERY, control, openExplore, removeStored, scatterCard, uploadOnDataTab } from './exploreSetup';

/**
 * E2 (review of the scatter plot explorer): a control that the chosen plot
 * type cannot use is not offered as if it worked.
 *
 * Real repo data: backend/sample_data/refinery_margins.csv.
 *
 * Before: with Plot Type = Hexbin (a density map with no colour groups, no
 * trend line and no facets) the Color By, Trendline and Faceted controls all
 * stayed enabled, and changing them did nothing.
 */
async function unavailable(target: Locator): Promise<boolean> {
  if ((await target.count()) === 0) return true;
  if (!(await target.first().isVisible())) return true;
  return target.first().isDisabled();
}

test.describe('ACCEPT-EXPLORE-E2-CONTROLS', () => {
  test('Hexbin does not offer colour, trend line or facet controls it ignores', async ({ page }) => {
    test.setTimeout(180_000);
    let fileId: string | null = null;
    try {
      fileId = await uploadOnDataTab(page, REFINERY);
      await openExplore(page);

      const card = await scatterCard(page);
      const trendline = control(card, /^Trendline$/);
      const colorBy = control(card, /^Color By$/);
      const facet = control(card, /^Facet/);

      // On the plain scatter the trend line and colour controls work.
      await control(card, /^Plot Type$/).selectOption({ label: 'Scatter' });
      await expect(trendline).toBeEnabled();
      await expect(colorBy).toBeEnabled();

      await control(card, /^Plot Type$/).selectOption({ label: 'Hexbin' });
      await page.waitForTimeout(800);
      const state = {
        trendline: await unavailable(trendline),
        colorBy: await unavailable(colorBy),
        facet: await unavailable(facet),
      };
      console.log(`[e2-controls] unavailable under Hexbin: ${JSON.stringify(state)}`);
      expect(state).toEqual({ trendline: true, colorBy: true, facet: true });
    } finally {
      await removeStored(page.request, fileId);
    }
  });
});
