import { test, expect } from '@playwright/test';
import {
  REFINERY,
  control,
  markerTraces,
  openExplore,
  readPlot,
  removeStored,
  scatterCard,
  uploadOnDataTab,
} from './exploreSetup';

/**
 * E2 (review of the scatter plot explorer): colouring by month lists the
 * months in calendar order.
 *
 * Real repo data: backend/sample_data/refinery_margins.csv (monthly, 2006 to
 * 2021, so every calendar month is present).
 *
 * Before: the legend read 1, 10, 11, 12, 2, 3, ... 9 (text order).
 */
const MONTH_NAMES = ['jan', 'feb', 'mar', 'apr', 'may', 'jun', 'jul', 'aug', 'sep', 'oct', 'nov', 'dec'];

function monthNumber(label: string): number {
  const text = label.trim().toLowerCase();
  if (/^\d{1,2}$/.test(text)) return Number(text);
  const idx = MONTH_NAMES.findIndex((name) => text.startsWith(name));
  return idx >= 0 ? idx + 1 : Number.NaN;
}

test.describe('ACCEPT-EXPLORE-E2-MONTHS', () => {
  test('Color By Month orders the legend January to December', async ({ page }) => {
    test.setTimeout(180_000);
    let fileId: string | null = null;
    try {
      fileId = await uploadOnDataTab(page, REFINERY);
      await openExplore(page);

      const card = await scatterCard(page);
      await control(card, /^Color By$/).selectOption({ label: 'Month' });
      await page.waitForTimeout(1_000);
      const names = markerTraces(await readPlot(card)).map((t) => t.name);
      console.log(`[e2-months] legend order: ${names.join(', ')}`);
      const months = names.map(monthNumber);
      expect(months).toEqual([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]);
    } finally {
      await removeStored(page.request, fileId);
    }
  });
});
