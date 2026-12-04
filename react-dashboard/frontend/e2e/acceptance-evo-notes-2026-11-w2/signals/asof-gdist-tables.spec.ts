import { test, expect } from '@playwright/test';
import { AS_OF_TABLES, cellGaps, openSignals, overhang, runAsofWithDefaults } from './signalsSetup';

/**
 * S1: the result tables of an as-of run on the GDIST FVM generator are readable.
 *
 * One real run with the form's defaults (planted and null forward curves, 1,800
 * daily rows per plant, two plants).
 *
 * Before:
 *  - the tables had no space between cells, so neighbouring values read as one:
 *    "4.0240.7380.832" in the selection table at 390px, "holdout1" in the trade
 *    table at 1440px;
 *  - at 390px the trade table ran 33px past the right edge of the panel, with
 *    nothing to scroll, so its last column was cut off.
 */
const MIN_GAP_PX = 6;

test.describe('ACCEPT-SIGNALS-S1 as-of tables', () => {
  test('neighbouring values are apart and tables stay inside the panel', async ({ page }) => {
    test.setTimeout(1_800_000);
    await page.setViewportSize({ width: 1440, height: 900 });
    await openSignals(page);
    await runAsofWithDefaults(page);

    for (const viewport of [
      { width: 1440, height: 900 },
      { width: 390, height: 844 },
    ]) {
      await page.setViewportSize(viewport);
      await page.waitForTimeout(1_500);
      const tooClose: string[] = [];
      for (const id of AS_OF_TABLES) {
        const scope = page.getByTestId(`${id}-planted`);
        const table = id === 'asof-trade' ? scope.locator('table') : scope;
        await expect(table).toBeVisible();
        const gaps = await cellGaps(table);
        expect(gaps.length, `${id}: cell pairs measured`).toBeGreaterThan(5);
        const worst = gaps.reduce((a, b) => (b.gap < a.gap ? b : a));
        console.log(`[s1] ${viewport.width}px ${id}: smallest gap ${worst.gap}px between "${worst.left}" and "${worst.right}"`);
        if (worst.gap < MIN_GAP_PX) tooClose.push(`${id}: ${worst.gap}px between "${worst.left}" and "${worst.right}"`);
      }
      expect.soft(tooClose, `cells closer than ${MIN_GAP_PX}px at ${viewport.width}px`).toEqual([]);
    }

    // Still at 390px: no table reaches past the panel's right edge.
    const past: string[] = [];
    for (const variant of ['planted', 'null']) {
      for (const id of AS_OF_TABLES) {
        const scope = page.getByTestId(`${id}-${variant}`);
        const table = id === 'asof-trade' ? scope.locator('table') : scope;
        if ((await table.count()) === 0) continue; // the null variant simulates no trades
        const extra = await overhang(table, 'asof-panel');
        console.log(`[s1] 390px ${id}-${variant}: ${extra}px past the panel edge`);
        if (extra > 1) past.push(`${id}-${variant}: ${extra}px`);
      }
    }
    expect.soft(past, 'tables past the right edge of the as-of panel at 390px').toEqual([]);
  });
});
