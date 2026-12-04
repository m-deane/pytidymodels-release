import { expect, test, type Page } from '@playwright/test';

import { FIXTURES, gotoStudioData, uploadCsv } from './helpers';

/**
 * Slice C: Classic shell and shared primitives on iPad Pro 12.9 (Safari sizes).
 * Chromium touch emulation is not WebKit, so a pass here does not replace a
 * device pass; it pins the CSS and DOM contracts the Slice C items change.
 */

const ORIENTATIONS = [
  { name: 'portrait 1024x1366', viewport: { width: 1024, height: 1366 } },
  { name: 'landscape 1366x1024', viewport: { width: 1366, height: 1024 } },
] as const;

/** Heights of visible buttons under 44px, with a name to debug against. */
async function shortButtons(page: Page): Promise<string[]> {
  return page.evaluate(() => {
    const out: string[] = [];
    for (const el of Array.from(document.querySelectorAll('button'))) {
      const style = getComputedStyle(el);
      if (style.display === 'none' || style.visibility === 'hidden') continue;
      const r = el.getBoundingClientRect();
      if (r.width === 0 || r.height === 0) continue;
      if (el.closest('.skip-link, .js-plotly-plot') || el.getAttribute('role') === 'switch') continue;
      if (r.height < 43.5) {
        const label = el.getAttribute('aria-label') || (el.textContent || '').trim().slice(0, 40);
        out.push(`${label || '(unnamed)'} h=${r.height.toFixed(1)}`);
      }
    }
    return out;
  });
}

for (const orientation of ORIENTATIONS) {
  test.describe(`classic shell, ${orientation.name}`, () => {
    test.use({
      viewport: orientation.viewport,
      hasTouch: true,
      isMobile: true,
      deviceScaleFactor: 2,
    });

    test('every visible button on /workflow/build is at least 44px high', async ({ page }) => {
      await uploadCsv(page, FIXTURES.tabular);
      await page.goto('/workflow/build');
      await expect(page.locator('#main-content')).toBeVisible();
      await expect(page.getByRole('heading', { level: 1 })).toBeVisible();
      // Let lazy sections mount before measuring.
      await page.waitForLoadState('networkidle');
      expect(await shortButtons(page)).toEqual([]);
    });

    test('every visible button on /dashboard/details is at least 44px high', async ({ page }) => {
      await gotoStudioData(page);
      await page.goto('/dashboard/details');
      await expect(page.getByRole('heading', { level: 1 })).toBeVisible();
      await page.waitForLoadState('networkidle');
      expect(await shortButtons(page)).toEqual([]);
    });

    test('a route change resets main scrollTop to 0', async ({ page }) => {
      await uploadCsv(page, FIXTURES.tabular);
      const main = page.locator('#main-content');
      const maxScroll = await main.evaluate((el) => el.scrollHeight - el.clientHeight);
      expect(maxScroll).toBeGreaterThan(50);
      await main.evaluate((el) => {
        el.scrollTop = el.scrollHeight;
      });
      expect(await main.evaluate((el) => el.scrollTop)).toBeGreaterThan(0);

      await page.locator('[data-nav-id="build"]').tap();
      await expect(page).toHaveURL(/\/workflow\/build/);
      await expect.poll(() => main.evaluate((el) => el.scrollTop)).toBe(0);
    });

    test('a tap outside the Palette menu closes it', async ({ page }) => {
      await gotoStudioData(page);
      const trigger = page.getByRole('button', { name: /colour palette/i });
      await trigger.tap();
      const menu = page.getByRole('menu', { name: 'Colour palette' });
      await expect(menu).toBeVisible();
      // Palette menu is capped so it cannot run off a short viewport.
      const box = await menu.boundingBox();
      expect(box!.height).toBeLessThanOrEqual(orientation.viewport.height * 0.7 + 1);

      await page.getByRole('heading', { level: 1 }).tap();
      await expect(menu).toBeHidden();
    });

    test('Modal mounts under document.body, outside #root', async ({ page }) => {
      await uploadCsv(page, FIXTURES.miniTs);
      await page.getByRole('button', { name: 'Expand data preview' }).tap();
      const dialog = page.getByRole('dialog', { name: 'Data preview' });
      await expect(dialog).toBeVisible();
      const underBody = await dialog.evaluate((el) => {
        let node: HTMLElement | null = el;
        while (node && node.parentElement !== document.body) node = node.parentElement;
        const root = document.getElementById('root');
        return { hasTop: node !== null, inRoot: !!root && root.contains(el) };
      });
      expect(underBody).toEqual({ hasTop: true, inRoot: false });
    });

    test('Help menu reaches the keyboard shortcuts panel by touch', async ({ page }) => {
      await gotoStudioData(page);
      await page.getByRole('button', { name: 'Help', exact: true }).tap();
      await page.getByRole('menuitem', { name: 'Keyboard shortcuts' }).tap();
      await expect(page.getByRole('dialog', { name: /keyboard shortcuts/i })).toBeVisible();
    });

    test('the rail can collapse to the compact rail and the choice persists', async ({ page }) => {
      await gotoStudioData(page);
      const toggle = page.getByRole('button', { name: 'Collapse sidebar' });
      await expect(toggle).toBeVisible();
      await toggle.tap();
      const rail = page.getByRole('navigation', { name: 'Primary' });
      await expect.poll(async () => (await rail.boundingBox())!.width).toBe(72);
      await page.reload();
      await expect.poll(async () => (await rail.boundingBox())!.width).toBe(72);
    });
  });
}
