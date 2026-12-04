import { test, expect, type Page } from '@playwright/test';

/**
 * Example Datasets come from the server's listing, and a bundled dataset loads
 * with the roles that listing declares for it.
 *
 * Real backend, real bundled files. Without the declared roles the name and
 * dtype heuristic picks `temperature` for the gas demand panel and `open` for
 * the futures panel, and no group for either.
 */
const TARGET = 'Target variable (required)';

/** The Grouping Column select has no accessible name of its own; find it by its label text. */
function groupSelect(page: Page) {
  return page
    .locator('div')
    .filter({ has: page.locator('label', { hasText: 'Grouping Column' }) })
    .last()
    .locator('select');
}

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

async function loadExample(page: Page, fileName: string): Promise<number> {
  const library = page.locator('details').filter({ hasText: 'Example Datasets' });
  if (!(await library.evaluate((d) => (d as HTMLDetailsElement).open))) {
    await library.locator('summary').click();
  }
  const entry = library.getByRole('button', { name: new RegExp(`^${fileName.replace('.', '\\.')}`) });
  await entry.scrollIntoViewIfNeeded();
  const started = Date.now();
  await entry.click();
  await expect(page.getByLabel(TARGET)).not.toHaveValue('', { timeout: 120_000 });
  return Date.now() - started;
}

async function dismissMessages(page: Page) {
  const dismissAll = page.getByRole('button', { name: 'Dismiss all' });
  if (await dismissAll.isVisible().catch(() => false)) await dismissAll.click();
  for (const close of await page.getByRole('button', { name: 'Dismiss notification' }).all()) {
    await close.click({ timeout: 2_000 }).catch(() => undefined);
  }
}

const CASES = [
  { file: 'european_gas_demand.csv', target: 'gas_demand', group: 'country', rows: '96,432' },
  { file: 'commodity_futures.csv', target: 'close', group: 'commodity', rows: '135,295' },
  { file: 'airpassengers.csv', target: 'passengers', group: '', rows: '144' },
] as const;

test.describe('example datasets and their declared roles', () => {
  test.beforeEach(async ({ page }) => {
    await page.setViewportSize({ width: 1440, height: 900 });
    await openDataTab(page);
  });

  test('the list is the server listing: one entry per bundled dataset', async ({ page }) => {
    const listing = await page.request.get('/api/data/sample-datasets');
    expect(listing.ok()).toBeTruthy();
    const bundled: Array<{ name: string; rows: number }> = await listing.json();
    const library = page.locator('details').filter({ hasText: 'Example Datasets' });

    await expect(library.getByText(`${bundled.length} available`)).toBeAttached();
    for (const dataset of bundled) {
      const entry = library.getByRole('button', { name: new RegExp(`^${dataset.name}\\.csv`) });
      await expect(entry).toHaveCount(1);
      await expect(entry).toContainText(`${dataset.rows.toLocaleString('en-US')} rows`);
    }
    // Entries that never had a file on the server are gone.
    await expect(library.getByRole('button', { name: /walmart_sales|rossmann_store|m5_sales/ })).toHaveCount(0);
  });

  for (const example of CASES) {
    test(`${example.file} loads with target ${example.target} and group "${example.group}"`, async ({ page }, testInfo) => {
      test.setTimeout(240_000);
      const elapsed = await loadExample(page, example.file);
      console.log(`[example-dataset-roles] ${example.file}: target filled ${elapsed} ms after the click`);

      await expect(page.getByLabel(TARGET)).toHaveValue(example.target);
      await expect(groupSelect(page)).toHaveValue(example.group);
      await expect(page.getByText(`${example.rows} rows`).first()).toBeAttached();
      await dismissMessages(page);
      await page.screenshot({ path: testInfo.outputPath(`${example.file}.png`) });
    });
  }

  test('the preview opens from the Column Role Assignment header on the first screen', async ({ page }, testInfo) => {
    await page.setViewportSize({ width: 1536, height: 864 });
    await loadExample(page, 'refinery_margins.csv');
    await dismissMessages(page);

    // Choosing the entry left the page scrolled down to the library; go back to the top.
    const button = page.getByRole('button', { name: 'Preview data' });
    await expect(button).toBeVisible();
    await page.locator('#page-title').hover();
    await page.mouse.wheel(0, -50_000);
    await expect
      .poll(async () => (await button.boundingBox())?.y ?? -1, { timeout: 10_000 })
      .toBeGreaterThanOrEqual(0);
    const box = await button.boundingBox();
    expect(box).not.toBeNull();
    expect(box!.y + box!.height).toBeLessThanOrEqual(864);
    // The inline preview card is below the first screen at this size.
    const inline = await page.getByRole('button', { name: 'Expand data preview' }).boundingBox();
    expect(inline).not.toBeNull();
    expect(inline!.y).toBeGreaterThan(864);

    await button.click();
    const dialog = page.getByRole('dialog', { name: 'Data preview' });
    await expect(dialog).toBeVisible();
    await expect(dialog.getByRole('table')).toBeVisible();
    await page.screenshot({ path: testInfo.outputPath('preview-from-roles-header.png') });
    await page.keyboard.press('Escape');
    await expect(dialog).toBeHidden();
  });
  for (const example of CASES.filter((c) => c.group !== '')) {
    test(`${example.file} keeps its declared roles when it is selected again`, async ({ page }) => {
      test.setTimeout(360_000);
      await loadExample(page, example.file);
      await expect(page.getByLabel(TARGET)).toHaveValue(example.target);
      await dismissMessages(page);
      await loadExample(page, 'airpassengers.csv');
      await expect(page.getByLabel(TARGET)).toHaveValue('passengers');
      await expect(groupSelect(page)).toHaveValue('');
      await dismissMessages(page);

      // Back to the first dataset through its row in Uploaded Files.
      const row = page.locator('p[title="' + example.file + '"]');
      await row.scrollIntoViewIfNeeded();
      await row.click();
      await expect(page.getByLabel(TARGET)).toHaveValue(example.target, { timeout: 30_000 });
      await expect(groupSelect(page)).toHaveValue(example.group);
    });
  }

  for (const width of [390, 430]) {
    test(`the Column Role Assignment header stays inside its card at ${width}px`, async ({ page }, testInfo) => {
      test.setTimeout(240_000);
      await page.setViewportSize({ width, height: 844 });
      await loadExample(page, 'airpassengers.csv');
      await dismissMessages(page);

      const preview = page.getByTestId('roles-preview-data');
      await preview.scrollIntoViewIfNeeded();
      await expect(preview).toBeVisible();
      const measured = await page.evaluate(() => {
        const main = document.querySelector('main')!;
        const button = document.querySelector('[data-testid="roles-preview-data"]')!;
        const header = button.parentElement!.parentElement!;
        const card = header.parentElement!.getBoundingClientRect();
        const all = header.querySelector('button[aria-label="Show advanced column configuration"]')!;
        return {
          mainScrollWidth: main.scrollWidth,
          mainClientWidth: main.clientWidth,
          cardRight: card.right,
          allColumnsRight: all.getBoundingClientRect().right,
          previewRight: button.getBoundingClientRect().right,
        };
      });
      console.log(`[example-dataset-roles] header at ${width}: ${JSON.stringify(measured)}`);
      await page.screenshot({ path: testInfo.outputPath(`roles-header-${width}.png`) });
      expect(measured.allColumnsRight).toBeLessThanOrEqual(measured.cardRight);
      expect(measured.previewRight).toBeLessThanOrEqual(measured.cardRight);
      expect(measured.mainScrollWidth).toBe(measured.mainClientWidth);

      await preview.click();
      await expect(page.getByRole('dialog', { name: 'Data preview' })).toBeVisible();
    });
  }

  for (const zoom of [100, 125]) {
    test(`the breadcrumb is never cut mid-word at 390px and ${zoom}% zoom`, async ({ page }, testInfo) => {
      await page.addInitScript((level) => {
        try {
          localStorage.setItem('ui-zoom', JSON.stringify({ state: { zoom: level }, version: 0 }));
        } catch {
          /* storage unavailable */
        }
      }, zoom);
      await page.setViewportSize({ width: 390, height: 844 });
      await page.reload();
      await expect(page.locator('header select[aria-label="Zoom"]')).toHaveValue(String(zoom), { timeout: 60_000 });
      const trail = await page.evaluate(() => {
        const nav = document.querySelector('nav[aria-label="Breadcrumb"]')!;
        const list = nav.querySelector('ol')!;
        const edge = nav.getBoundingClientRect().right;
        return {
          navWidth: nav.getBoundingClientRect().width,
          shown: getComputedStyle(list).display !== 'none',
          crumbs: Array.from(list.querySelectorAll('li:not([aria-hidden])')).map((li) => ({
            text: li.textContent,
            width: li.getBoundingClientRect().width,
            inside: li.getBoundingClientRect().right <= edge + 0.5,
            ellipsis: getComputedStyle(li).textOverflow === 'ellipsis',
          })),
        };
      });
      console.log(`[example-dataset-roles] breadcrumb at 390/${zoom}%: ${JSON.stringify(trail)}`);
      await page.locator('header').screenshot({ path: testInfo.outputPath(`breadcrumb-390-${zoom}.png`) });
      // Either the trail is left to the page header, or every part lies inside
      // the bar and shortens with an ellipsis.
      if (trail.shown) {
        for (const crumb of trail.crumbs) {
          expect(crumb.inside, crumb.text ?? '').toBe(true);
          expect(crumb.ellipsis, crumb.text ?? '').toBe(true);
          expect(crumb.width, crumb.text ?? '').toBeGreaterThan(0);
        }
      }
      await expect(page.locator('#page-title')).toBeVisible();
    });
  }
});
