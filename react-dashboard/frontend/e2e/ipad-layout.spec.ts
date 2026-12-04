import { expect, test, type Page } from '@playwright/test';

import { FIXTURES, uploadCsv } from './helpers';

/**
 * Layout regressions found in the post-#374 iPad screenshot pass.
 * Chromium touch emulation is not WebKit, so these pin geometry only.
 */

const LANDSCAPE = { width: 1366, height: 1024 } as const;
const ORIENTATIONS = [
  { name: 'portrait 1024x1366', viewport: { width: 1024, height: 1366 } },
  { name: 'landscape 1366x1024', viewport: LANDSCAPE },
] as const;

async function openHub(page: Page) {
  await page.addInitScript(() => {
    try {
      const key = 'onboarding-storage';
      const existing = localStorage.getItem(key);
      const parsed = existing ? JSON.parse(existing) : { state: {}, version: 0 };
      parsed.state = { ...(parsed.state || {}), hasSeenWizard: true, showWizard: false };
      localStorage.setItem(key, JSON.stringify(parsed));
    } catch {
      /* ignore */
    }
  });
  await page.goto('/');
  const skip = page.getByRole('button', { name: /skip tour/i });
  if (await skip.isVisible({ timeout: 1_500 }).catch(() => false)) {
    await skip.click();
  }
}

test.describe('Data screen, landscape 1366x1024 with the sidebar open', () => {
  test.use({ viewport: LANDSCAPE, hasTouch: true, isMobile: true, deviceScaleFactor: 2 });

  test.beforeEach(async ({ page }) => {
    await uploadCsv(page, FIXTURES.miniTs);
    await expect(page.getByLabel('Target variable (required)')).toBeVisible({ timeout: 30_000 });
  });

  test('the uploaded file name is shown in full, not clipped to a fragment', async ({ page }) => {
    // Scope to the Uploaded Files row (the preview header also shows the name).
    const row = page.getByRole('button', { name: 'Remove mini_ts.csv' }).locator('xpath=..');
    const name = row.getByText('mini_ts.csv', { exact: true });
    await expect(name).toBeVisible();
    const fit = await name.evaluate((el) => ({ scroll: el.scrollWidth, client: el.clientWidth }));
    expect(fit.client).toBeGreaterThan(0);
    expect(fit.scroll).toBeLessThanOrEqual(fit.client + 1);
  });

  test('each column-role control is at least 200px wide', async ({ page }) => {
    const widths = await page.getByText('Date Column', { exact: true }).evaluate((label) => {
      const cell = label.closest('div');
      const grid = cell?.parentElement;
      return grid ? Array.from(grid.children).map((c) => c.getBoundingClientRect().width) : [];
    });
    expect(widths).toHaveLength(3);
    for (const w of widths) expect(w).toBeGreaterThanOrEqual(200);
  });

  test('scrolled to the end, the date range is not hidden behind the Continue dock', async ({ page }) => {
    const dock = page.getByTestId('data-continue-dock');
    await expect(dock).toBeVisible();
    await page.evaluate(() => {
      const main = document.getElementById('main-content');
      if (main) main.scrollTop = main.scrollHeight;
    });
    const range = page.getByText('Date Range', { exact: false }).filter({ visible: true }).first();
    await expect(range).toBeVisible();
    const r = await range.boundingBox();
    const d = await dock.boundingBox();
    expect(r).not.toBeNull();
    expect(d).not.toBeNull();
    expect(r!.y + r!.height).toBeLessThanOrEqual(d!.y + 1);
  });
});

for (const o of ORIENTATIONS) {
  test.describe(`hub Build focus, ${o.name}`, () => {
    test.use({ viewport: o.viewport, hasTouch: true, isMobile: true, deviceScaleFactor: 2 });

    test('opening the Model stage lands the Model heading below the sticky builder band', async ({ page }) => {
      await openHub(page);
      await expect(page.getByText('Mission Overview')).toBeVisible({ timeout: 30_000 });
      await page.getByRole('button', { name: /Stage 3 of 7: Model/ }).tap();
      const section = page.locator('#section-model');
      await expect(section).toBeVisible({ timeout: 30_000 });
      const band = page.getByTestId('builder-header');
      await expect(band).toBeVisible();
      // Let the scroll-to settle (smooth scroll, then lazy panels above it).
      await expect
        .poll(
          async () => {
            const a = await section.boundingBox();
            await page.waitForTimeout(250);
            const b = await section.boundingBox();
            return a && b ? Math.abs(a.y - b.y) : 999;
          },
          { timeout: 15_000 },
        )
        .toBeLessThan(1);
      const s = await section.boundingBox();
      const h = await band.boundingBox();
      console.log(`[ipad-layout] ${o.name} section.y=${s?.y} band.bottom=${h ? h.y + h.height : 'n/a'}`);
      expect(s!.y).toBeGreaterThanOrEqual(h!.y + h!.height - 1);
    });
  });
}

/** The stage the hub pipeline marks as current (aria-current="step"). */
async function currentPipelineStage(page: Page): Promise<string> {
  return page.evaluate(() =>
    Array.from(document.querySelectorAll('[data-orbital-pipeline] button'))
      .filter((n) => n.getAttribute('aria-current') === 'step')
      .map((n) => n.getAttribute('aria-label') ?? '')
      .join('|'),
  );
}

test.describe('hub pipeline keeps the chosen stage (H-P1-16), landscape 1366x1024', () => {
  test.use({ viewport: LANDSCAPE, hasTouch: true, isMobile: true, deviceScaleFactor: 2 });

  test('a chosen stage survives the jump and later layout settling', async ({ page }) => {
    await openHub(page);
    await expect(page.getByText('Mission Overview')).toBeVisible({ timeout: 30_000 });
    await page.getByRole('button', { name: /Stage 3 of 7: Model/ }).tap();
    await expect(page.locator('#section-model')).toBeVisible({ timeout: 30_000 });
    // Longer than any smooth scroll or lazy panel settling.
    await page.waitForTimeout(3_000);
    await page.getByRole('button', { name: 'Back to hub' }).tap();
    await expect(page.getByText('Mission Overview')).toBeVisible();
    expect(await currentPipelineStage(page)).toContain('Model');
  });

  test('scrolling by hand releases the pin and the stepper follows the scroll', async ({ page }) => {
    await openHub(page);
    await expect(page.getByText('Mission Overview')).toBeVisible({ timeout: 30_000 });
    await page.getByRole('button', { name: /Stage 3 of 7: Model/ }).tap();
    const band = page.getByTestId('builder-header');
    await expect(band.getByRole('tab', { selected: true })).toHaveAccessibleName(/Model/, { timeout: 30_000 });
    // Wheel back to the top of the builder over the scroller.
    const box = await page.locator('#section-model').boundingBox();
    await page.mouse.move(box!.x + 40, box!.y + 40);
    for (let i = 0; i < 12; i += 1) await page.mouse.wheel(0, -600);
    await expect(band.getByRole('tab', { selected: true })).toHaveAccessibleName(/Data/, { timeout: 10_000 });
  });
});
