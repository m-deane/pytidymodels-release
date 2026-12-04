import { test, expect } from '@playwright/test';
import { intersects, openSignals, partBox, runAsofWithDefaults } from './signalsSetup';

/**
 * S1: on the charts of an as-of run the legend does not sit on the x-axis title.
 *
 * One real run with the form's defaults on the GDIST FVM generator, in a
 * 1440x900 window (planted and null side by side, each chart about 565px wide).
 *
 * Before: on six of a variant's eight charts the legend overlapped the x-axis
 * title, for example "Months ahead" underneath "Single-variable baseline" on
 * the error chart and "Entry horizon (months ahead)" underneath "tuning" on the
 * signal IC chart.
 */
test.describe('ACCEPT-SIGNALS-S1 as-of charts', () => {
  test('chart legends do not cover the x-axis title', async ({ page }) => {
    test.setTimeout(1_800_000);
    await page.setViewportSize({ width: 1440, height: 900 });
    await openSignals(page);
    await runAsofWithDefaults(page);
    await page.waitForTimeout(1_500);

    const covered: string[] = [];
    let withLegend = 0;
    for (const figure of await page.locator('[data-testid^="signal-chart-planted-"]').all()) {
      const id = (await figure.getAttribute('data-testid')) ?? '';
      await figure.scrollIntoViewIfNeeded();
      const legend = await partBox(figure, '.legend');
      const title = await partBox(figure, '.xtitle');
      if (!legend || !title) continue;
      withLegend += 1;
      if (intersects(legend, title)) covered.push(id);
    }
    expect(withLegend, 'charts that have both a legend and an x-axis title').toBeGreaterThanOrEqual(6);
    expect(covered, 'charts whose legend overlaps the x-axis title').toEqual([]);
  });
});
