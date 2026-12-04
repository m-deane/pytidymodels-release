import { test, expect } from '@playwright/test';
import {
  JODI,
  control,
  openExplore,
  readPlot,
  removeStored,
  scatterCard,
  uploadOnDataTab,
} from './acceptance-evo-notes-2026-11-w2/explore/exploreSetup';

/**
 * Facet By on a variable with more values than the explorer draws panels for.
 *
 * Real backend, real repo data: backend/sample_data/jodi_crude_production.csv
 * (13,121 rows, 2002 to 2024: 23 years). Month (12 values) and Quarter (4)
 * are drawn as panels; Year (23) is drawn as one plot, and the card says so.
 */
test.describe('Scatter explorer: Facet By over the panel limit', () => {
  test('Facet By Year on 23 years draws one plot and explains why', async ({ page }) => {
    test.setTimeout(240_000);
    await page.setViewportSize({ width: 1366, height: 768 });
    let fileId: string | null = null;
    try {
      fileId = await uploadOnDataTab(page, JODI);
      await openExplore(page);
      const card = await scatterCard(page);
      const facetBy = control(card, /^Facet By$/);
      await expect(facetBy).toBeEnabled({ timeout: 30_000 });
      const note = card.getByTestId('scatter-explorer-facet-limit');

      await facetBy.selectOption({ label: 'Month' });
      await expect.poll(async () => (await readPlot(card)).annotations.length, { timeout: 30_000 }).toBe(12);
      await expect(note).toHaveCount(0);

      await facetBy.selectOption({ label: 'Year' });
      await expect(note).toHaveText(
        'Year has 23 values. Facet By draws up to 20 panels, so one plot is shown.',
        { timeout: 30_000 },
      );
      const plot = await readPlot(card);
      console.log(`[facet-limit] Year: ${plot.annotations.length} panel titles, note "${await note.textContent()}"`);
      expect(plot.annotations).toHaveLength(0);

      await facetBy.selectOption({ label: 'Quarter' });
      await expect.poll(async () => (await readPlot(card)).annotations.length, { timeout: 30_000 }).toBe(4);
      await expect(note).toHaveCount(0);
    } finally {
      await removeStored(page.request, fileId);
    }
  });
});
