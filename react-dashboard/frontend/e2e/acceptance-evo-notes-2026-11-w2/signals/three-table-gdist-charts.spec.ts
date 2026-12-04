import { test, expect } from '@playwright/test';
import { openSignals, removeUploads, runThreeTableSignals, trackUploads, writeThreeTables } from './signalsSetup';

/**
 * S1: the charts of a signals run on the GDIST FVM tables fit their cards.
 *
 * Real backend, real fits: one generator plant as the long vintage table, the
 * forward curve and the settlements; a linear model refit at 24 forecast dates.
 *
 * Before: the server's figures carry their own pixel width (1120px for the two
 * heatmaps, 800px for the other two) and the page drew them at that width
 * whatever the card's size. In a 1440x900 window each card is about 600px
 * wide, so the right half of every chart, with its latest dates, colour bar or
 * legend, was cut off; on a 390px phone two thirds were.
 */
const KINDS = ['divergence_heatmap', 'coverage_heatmap', 'divergence_timeseries', 'divergence_distribution'];

test.describe('ACCEPT-SIGNALS-S1 three-table charts', () => {
  test('each chart is drawn no wider than its card', async ({ page }, testInfo) => {
    test.setTimeout(600_000);
    const tables = writeThreeTables(testInfo.outputPath('gdist-three-tables'));
    await page.setViewportSize({ width: 1440, height: 900 });
    const uploaded = trackUploads(page);
    try {
      await openSignals(page);
      await runThreeTableSignals(page, tables);

      const tooWide: string[] = [];
      for (const viewport of [
        { width: 1440, height: 900 },
        { width: 390, height: 844 },
      ]) {
        await page.setViewportSize(viewport);
        await page.waitForTimeout(1_500);
        for (const kind of KINDS) {
          const figure = page.getByTestId(`signal-chart-${kind}`);
          await figure.scrollIntoViewIfNeeded();
          const card = (await figure.boundingBox())?.width ?? 0;
          const plot = (await figure.locator('.main-svg').first().boundingBox())?.width ?? 0;
          console.log(`[s1] ${viewport.width}px ${kind}: card ${Math.round(card)}px, chart ${Math.round(plot)}px`);
          expect(card, `${kind} card at ${viewport.width}px`).toBeGreaterThan(200);
          expect(plot, `${kind} chart at ${viewport.width}px`).toBeGreaterThan(150);
          if (plot > card + 1) tooWide.push(`${kind} at ${viewport.width}px: chart ${Math.round(plot)}px in a ${Math.round(card)}px card`);
        }
      }
      expect(tooWide, 'charts wider than their card').toEqual([]);
    } finally {
      await removeUploads(page.request, uploaded);
    }
  });
});
