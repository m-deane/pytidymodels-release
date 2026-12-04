import { test, expect, type Page } from '@playwright/test';
import {
  control,
  gdistAsOf,
  openExplore,
  readPanels,
  removeStored,
  scatterCard,
  uploadOnDataTab,
} from './exploreSetup';

/**
 * E5: Explore supports as-of (vintage) tables and shows how a relationship
 * changes from one as-of date to the next.
 *
 * As-of data: the GDIST generator (_md/__data/generate_gdist_fvm_synthetic.py)
 * turned into a vintage table: 48 monthly observations, each published twice
 * (a first release and one revision), 96 rows, columns as_of_date and date.
 *
 * Before:
 *  - the scatter explorer drew all 96 rows together (every month twice) and
 *    offered no as-of choice: Color By listed only "None" and nothing on the
 *    page mentioned the vintage column;
 *  - the upload took as_of_date as the vintage column and left the Date
 *    Column empty, so the time series card asked for a date column and an
 *    as-of snapshot could not be applied until the user picked one.
 */
function dateColumnSelect(page: Page) {
  return page
    .locator('label')
    .filter({ hasText: /^\s*Date Column\s*$/ })
    .locator('xpath=..')
    .locator('select');
}

test.describe('ACCEPT-EXPLORE-E5', () => {
  test('the scatter explorer facets by as-of date, each panel a point-in-time snapshot', async ({ page }) => {
    test.setTimeout(240_000);
    let fileId: string | null = null;
    try {
      fileId = await uploadOnDataTab(page, gdistAsOf());
      await expect(page.getByLabel('Vintage column')).toHaveValue('as_of_date', { timeout: 30_000 });
      const dateColumn = dateColumnSelect(page);
      if ((await dateColumn.inputValue()) !== 'date') await dateColumn.selectOption('date');
      await openExplore(page);

      const card = await scatterCard(page);
      const facetBy = control(card, /^Facet By$/);
      await expect(facetBy, 'a Facet By select').toBeVisible({ timeout: 10_000 });
      const options = await facetBy.locator('option').allInnerTexts();
      const asOf = options.find((text) => /as[- ]of/i.test(text));
      console.log(`[e5] Facet By options: ${options.join(', ')}`);
      expect(asOf, 'an as-of option in Facet By').toBeTruthy();
      await facetBy.selectOption({ label: asOf as string });
      await page.waitForLoadState('networkidle').catch(() => undefined);
      await page.waitForTimeout(1_500);

      const panels = await readPanels(card);
      console.log(`[e5] panels: ${panels.map((p) => `${p.title} (${p.points})`).join(', ')}`);
      expect(panels.length).toBeGreaterThanOrEqual(2);
      const days = panels.map((p) => p.title.match(/\d{4}-\d{2}-\d{2}/)?.[0] ?? '');
      expect(days.every(Boolean), `every panel title carries its as-of date: ${panels.map((p) => p.title).join(' | ')}`).toBeTruthy();
      expect(new Set(days).size).toBe(days.length);

      // Each panel holds what was known on its as-of date: one row per month
      // published by then, at its latest vintage.
      for (const [i, day] of days.entries()) {
        const snapshot = await page.request.get(
          `/api/data/explore/${fileId}?vintage_column=as_of_date&as_of_date=${day}&as_of_selection=latest&date_column=date`,
        );
        expect(snapshot.ok(), await snapshot.text()).toBeTruthy();
        const { rows } = await snapshot.json();
        expect(panels[i].points, `points in the ${day} panel`).toBe(rows);
      }
    } finally {
      await removeStored(page.request, fileId);
    }
  });

  test('a vintage table keeps its observation date column after upload', async ({ page }) => {
    test.setTimeout(180_000);
    let fileId: string | null = null;
    try {
      fileId = await uploadOnDataTab(page, gdistAsOf());
      await expect(page.getByLabel('Vintage column')).toHaveValue('as_of_date', { timeout: 30_000 });
      const chosen = await dateColumnSelect(page).inputValue();
      console.log(`[e5] Date Column after upload: "${chosen}"`);
      expect(chosen).toBe('date');
    } finally {
      await removeStored(page.request, fileId);
    }
  });
});
