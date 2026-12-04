import { test, expect } from '@playwright/test';
import {
  chartCard,
  control,
  jodiWide,
  markerTraces,
  openExplore,
  readPlot,
  removeStored,
  scatterCard,
  uploadOnDataTab,
} from './exploreSetup';

/**
 * E2 (review of the scatter plot explorer): a missing value must not be drawn
 * as a zero.
 *
 * Real repo data: backend/sample_data/jodi_crude_production.csv reshaped to
 * one column per country. Argentina stops reporting after 2022-12, so its
 * last 18 months are empty cells; it also has 29 months of genuine zero
 * production.
 *
 * Before: the scatter of Argentina against Algeria drew all 270 months, with
 * 47 points at x = 0 (29 real zeros plus the 18 empty cells), and the
 * Argentina histogram counted 270 values.
 */
const COUNTRIES = ['Algeria', 'Argentina', 'Angola', 'Norway', 'Mexico'];

test.describe('ACCEPT-EXPLORE-E2-MISSING', () => {
  test('rows with an empty cell are left out of the scatter and the histogram', async ({ page }) => {
    test.setTimeout(180_000);
    const { upload, table } = jodiWide(COUNTRIES);
    const reported = table.filter((row) => row.Argentina !== undefined && row.Algeria !== undefined);
    const realZeros = reported.filter((row) => Number(row.Argentina) === 0).length;
    // The file itself has the gap this check is about.
    expect(table.length - reported.length).toBeGreaterThan(0);
    expect(realZeros).toBeGreaterThan(0);

    let fileId: string | null = null;
    try {
      fileId = await uploadOnDataTab(page, upload);
      await openExplore(page);

      const card = await scatterCard(page);
      await control(card, /^X Axis$/).selectOption({ label: 'Argentina' });
      await control(card, /^Y Axis$/).selectOption({ label: 'Algeria' });
      await page.waitForTimeout(1_000);
      const points = markerTraces(await readPlot(card)).flatMap((t) => t.x);
      console.log(
        `[e2-missing] scatter points ${points.length} (months reported by both: ${reported.length}), ` +
          `at x = 0: ${points.filter((v) => v === 0).length} (real zeros: ${realZeros})`,
      );
      expect(points.length).toBe(reported.length);
      expect(points.filter((v) => v === 0).length).toBe(realZeros);

      const distribution = await chartCard(page, 'distribution', /^Distribution$/);
      await distribution.getByLabel('Distribution column').selectOption({ label: 'Argentina (float64)' });
      await page.waitForTimeout(1_000);
      const values = (await readPlot(distribution)).traces.flatMap((t) => t.x);
      console.log(`[e2-missing] histogram values ${values.length}`);
      expect(values.length).toBe(reported.length);
    } finally {
      await removeStored(page.request, fileId);
    }
  });
});
