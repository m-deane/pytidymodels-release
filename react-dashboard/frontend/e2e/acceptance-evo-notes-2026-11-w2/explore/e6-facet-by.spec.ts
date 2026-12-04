import { test, expect } from '@playwright/test';
import {
  REFINERY,
  REFINERY_COUNTRIES,
  control,
  openExplore,
  readPanels,
  removeStored,
  scatterCard,
  uploadOnDataTab,
} from './exploreSetup';

/**
 * E6: the scatter plot explorer has a Facet By option.
 *
 * Real repo data: backend/sample_data/refinery_margins.csv (10 countries,
 * 192 months each, 2006 to 2021).
 *
 * Before: the only facet control was a "Faceted" tick box, disabled until a
 * Color By variable was chosen, and it could only split by that same
 * variable. One panel per country with the points coloured by year was not
 * possible.
 */
test.describe('ACCEPT-EXPLORE-E6', () => {
  test('Facet By splits the scatter into panels on its own variable', async ({ page }) => {
    test.setTimeout(180_000);
    let fileId: string | null = null;
    try {
      fileId = await uploadOnDataTab(page, REFINERY);
      await openExplore(page);

      const card = await scatterCard(page);
      const facetBy = control(card, /^Facet By$/);
      const labels = await card.locator('label').allInnerTexts();
      console.log(`[e6] scatter explorer controls: ${labels.join(', ')}`);
      await expect(facetBy, 'a Facet By select').toBeVisible({ timeout: 10_000 });
      await expect(facetBy).toBeEnabled();

      // Facet by country with no colour variable: one panel per country.
      const options = await facetBy.locator('option').allInnerTexts();
      const country = options.find((text) => /country/i.test(text));
      expect(country, `a country option among: ${options.join(', ')}`).toBeTruthy();
      await facetBy.selectOption({ label: country as string });
      await page.waitForTimeout(1_000);
      let panels = await readPanels(card);
      console.log(`[e6] panels: ${panels.map((p) => `${p.title} (${p.points})`).join(', ')}`);
      expect(panels.map((p) => p.title).sort()).toEqual([...REFINERY_COUNTRIES].sort());
      for (const panel of panels) expect(panel.points, `${panel.title} points`).toBe(192);

      // Colour by year inside those panels: 16 years in each of the 10 panels.
      await control(card, /^Color By$/).selectOption({ label: 'Year' });
      await page.waitForTimeout(1_000);
      panels = await readPanels(card);
      expect(panels).toHaveLength(REFINERY_COUNTRIES.length);
      for (const panel of panels) {
        expect(new Set(panel.series).size, `${panel.title} year colours`).toBe(16);
        expect(panel.points, `${panel.title} points`).toBe(192);
      }
    } finally {
      await removeStored(page.request, fileId);
    }
  });
});
