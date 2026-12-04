import { test, expect, type Page } from '@playwright/test';

/**
 * G2: the datasets bundled with the repository are offered in the Data tab.
 *
 * Real backend. The Example Datasets list is clicked through entry by entry
 * and the server's answer to each load request is recorded.
 *
 * Before:
 *  - four listed entries (walmart_sales, energy_demand, rossmann_store,
 *    m5_sales) had no dataset on the server, so choosing one answered 404 and
 *    raised "Sample dataset unavailable";
 *  - boston_housing was bundled on the server but not listed.
 */
const LOAD_PATH = /\/api\/data\/sample(?:s|-datasets)\/([^/]+)\/load$/;

async function openDataTab(page: Page) {
  await page.addInitScript(() => {
    try {
      localStorage.setItem(
        'onboarding-storage',
        JSON.stringify({ state: { hasSeenWizard: true, showWizard: false }, version: 0 }),
      );
    } catch {
      /* storage unavailable */
    }
  });
  await page.goto('/workflow/data');
  const skip = page.getByRole('button', { name: /skip tour/i });
  if (await skip.isVisible({ timeout: 2_000 }).catch(() => false)) await skip.click();
  await expect(page.getByText('Example Datasets')).toBeAttached({ timeout: 90_000 });
}

test.describe('ACCEPT-GLOBAL-G2', () => {
  test('every listed example loads, and every bundled dataset is listed', async ({ page }) => {
    test.setTimeout(300_000);
    await page.setViewportSize({ width: 1440, height: 900 });
    await openDataTab(page);

    const listing = await page.request.get('/api/data/sample-datasets');
    expect(listing.ok()).toBeTruthy();
    const bundled: string[] = (await listing.json()).map((d: { name: string }) => d.name);
    expect(bundled.length).toBeGreaterThan(0);

    const library = page.locator('details').filter({ hasText: 'Example Datasets' });
    // An example entry is a button that states its size ("57 rows 10 cols ...").
    const entries = library
      .getByRole('button')
      .filter({ hasText: /\d\s*rows/ })
      .filter({ hasText: /\d\s*cols/ });
    const openLibrary = async () => {
      if (!(await library.evaluate((d) => (d as HTMLDetailsElement).open))) {
        await library.locator('summary').click();
      }
    };
    await openLibrary();
    const count = await entries.count();
    expect(count).toBeGreaterThan(0);

    const refused: string[] = [];
    const loaded: string[] = [];
    for (let i = 0; i < count; i += 1) {
      await openLibrary();
      const entry = entries.nth(i);
      const label = ((await entry.innerText()).split('\n')[0] ?? '').trim();
      const [response] = await Promise.all([
        page.waitForResponse(
          (r) => r.request().method() === 'POST' && LOAD_PATH.test(new URL(r.url()).pathname),
          { timeout: 60_000 },
        ),
        entry.click(),
      ]);
      if (response.status() === 200) {
        const filename: string = (await response.json()).filename;
        loaded.push(filename.replace(/\.[^.]+$/, ''));
      } else {
        refused.push(`${label} -> HTTP ${response.status()}`);
      }
      // Clear any message the choice raised before the next one.
      for (const close of await page.getByRole('button', { name: 'Dismiss notification' }).all()) {
        await close.click({ timeout: 2_000 }).catch(() => undefined);
      }
    }
    console.log(`[example-datasets] listed=${count} loaded=${loaded.join(',')} refused=${refused.join(' | ')}`);

    // Every entry the list offers is a real dataset on the server.
    expect(refused).toEqual([]);
    // Every dataset the server bundles can be reached from the list.
    const missing = bundled.filter((name) => !loaded.includes(name));
    expect(missing).toEqual([]);
  });
});
