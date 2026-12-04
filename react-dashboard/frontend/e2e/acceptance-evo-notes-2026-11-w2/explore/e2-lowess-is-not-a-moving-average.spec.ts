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
 * E2 (review of the scatter plot explorer): a trend line labelled LOWESS is a
 * locally weighted regression, not a moving average of y.
 *
 * Real repo data: backend/sample_data/refinery_margins.csv, brent against
 * refinery_kbd (1,920 points).
 *
 * Before: the "LOWESS" line was the plain mean of y over a centred window of
 * 10% of the points in x order, point for point. A moving average shown under
 * its own name (no LOWESS option) also satisfies this check.
 */
function movingAverage(x: number[], y: number[]): number[] {
  const order = x.map((value, index) => ({ value, y: y[index] })).sort((a, b) => a.value - b.value);
  const sortedY = order.map((p) => p.y);
  const window = Math.max(3, Math.round(sortedY.length * 0.1));
  return sortedY.map((_, i) => {
    const slice = sortedY.slice(Math.max(0, i - Math.floor(window / 2)), Math.min(sortedY.length, i + Math.ceil(window / 2)));
    return slice.reduce((a, b) => a + b, 0) / slice.length;
  });
}

test.describe('ACCEPT-EXPLORE-E2-LOWESS', () => {
  test('the LOWESS trend line differs from a windowed mean of y', async ({ page }) => {
    test.setTimeout(180_000);
    let fileId: string | null = null;
    try {
      fileId = await uploadOnDataTab(page, REFINERY);
      await openExplore(page);

      const card = await scatterCard(page);
      await control(card, /^X Axis$/).selectOption({ label: 'brent' });
      await control(card, /^Y Axis$/).selectOption({ label: 'refinery_kbd' });
      const trendline = control(card, /^Trendline$/);
      const options = await trendline.locator('option').allInnerTexts();
      const lowess = options.find((text) => /lo(w)?ess/i.test(text));
      console.log(`[e2-lowess] trend line options: ${options.join(', ')}`);
      // Nothing is labelled LOWESS: the smoother is shown under its own name.
      if (!lowess) return;

      await trendline.selectOption({ label: lowess });
      await page.waitForTimeout(1_000);
      const plot = await readPlot(card);
      const markers = markerTraces(plot);
      const line = plot.traces.find((t) => t.mode === 'lines');
      expect(line, 'a trend line trace').toBeTruthy();
      const x = markers.flatMap((t) => t.x).map(Number);
      const y = markers.flatMap((t) => t.y).map(Number);
      const average = movingAverage(x, y);
      const drawn = (line?.y ?? []).map(Number);
      const gap =
        drawn.length === average.length
          ? Math.max(...drawn.map((value, i) => Math.abs(value - average[i])))
          : Number.POSITIVE_INFINITY;
      console.log(`[e2-lowess] largest gap between the drawn line and a 10% moving average: ${gap}`);
      expect(gap).toBeGreaterThan(1e-6);
    } finally {
      await removeStored(page.request, fileId);
    }
  });
});
