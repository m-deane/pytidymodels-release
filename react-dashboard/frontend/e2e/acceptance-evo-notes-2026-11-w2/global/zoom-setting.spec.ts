import { test, expect, type Locator, type Page } from '@playwright/test';

/**
 * G1: a zoom setting that applies on every page.
 *
 * Before: the dashboard had no zoom control. Text and controls were a fixed
 * size on every page and the only way to change it was the browser's own zoom.
 *
 * What this pins:
 *  - the top bar of every page carries a control whose accessible name
 *    contains "zoom" (a button that opens a list of percentages, or a select);
 *  - it offers at least one level below 100%;
 *  - choosing that level makes the page title smaller on every page;
 *  - the choice is still in effect after a reload.
 */
const ROUTES = [
  '/workflow/data',
  '/workflow/build',
  '/exploration',
  '/feature-selection',
  '/dashboard/details',
  '/dashboard/comparison',
] as const;

async function openRoute(page: Page, route: string) {
  await page.goto(route);
  const skip = page.getByRole('button', { name: /skip tour/i });
  if (await skip.isVisible({ timeout: 1_000 }).catch(() => false)) await skip.click();
  await expect(page.locator('#page-title')).toBeVisible({ timeout: 90_000 });
}

function zoomControl(page: Page): Locator {
  const bar = page.locator('header');
  return bar
    .getByRole('button', { name: /zoom/i })
    .or(bar.getByRole('combobox', { name: /zoom/i }))
    .first();
}

async function titleHeight(page: Page): Promise<number> {
  const box = await page.locator('#page-title').boundingBox();
  expect(box).not.toBeNull();
  return box!.height;
}

const percentOf = (text: string): number => {
  const match = text.match(/(\d+)\s*%/);
  return match ? Number(match[1]) : NaN;
};

/** Choose the smallest offered level below 100% and return it. */
async function chooseSmallestZoom(page: Page): Promise<number> {
  const control = zoomControl(page);
  await expect(control).toBeVisible({ timeout: 15_000 });
  const isSelect = await control.evaluate((el) => el.tagName === 'SELECT');
  if (isSelect) {
    const options = await control
      .locator('option')
      .evaluateAll((nodes) => nodes.map((n) => ({ value: (n as HTMLOptionElement).value, text: n.textContent ?? '' })));
    const below = options
      .map((o) => ({ ...o, percent: percentOf(o.text) }))
      .filter((o) => o.percent < 100)
      .sort((a, b) => a.percent - b.percent);
    expect(below.length, 'the zoom control offers a level below 100%').toBeGreaterThan(0);
    await control.selectOption(below[0].value);
    return below[0].percent;
  }
  await control.click();
  const choices = page
    .getByRole('menuitemradio')
    .or(page.getByRole('option'))
    .or(page.getByRole('radio'))
    .filter({ hasText: /\d+\s*%/ });
  await expect(choices.first()).toBeVisible({ timeout: 5_000 });
  const labels = await choices.allInnerTexts();
  const below = labels
    .map((text, index) => ({ index, percent: percentOf(text) }))
    .filter((c) => c.percent < 100)
    .sort((a, b) => a.percent - b.percent);
  expect(below.length, 'the zoom control offers a level below 100%').toBeGreaterThan(0);
  await choices.nth(below[0].index).click();
  return below[0].percent;
}

test.describe('ACCEPT-GLOBAL-G1', () => {
  test('a zoom setting in the top bar shrinks every page and survives a reload', async ({ page }) => {
    test.setTimeout(240_000);
    await page.setViewportSize({ width: 1440, height: 900 });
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

    // Title height on every page at the default zoom.
    const before: Record<string, number> = {};
    for (const route of ROUTES) {
      await openRoute(page, route);
      await expect(zoomControl(page), `zoom control on ${route}`).toBeVisible({ timeout: 15_000 });
      before[route] = await titleHeight(page);
    }

    const percent = await chooseSmallestZoom(page);
    expect(percent).toBeLessThan(100);

    // Each page is opened afresh, so this also covers the reload.
    for (const route of ROUTES) {
      await openRoute(page, route);
      const after = await titleHeight(page);
      console.log(`[zoom-setting] ${route}: ${before[route]} -> ${after} at ${percent}%`);
      expect(after, `page title on ${route} at ${percent}%`).toBeLessThan(before[route] * 0.97);
      // The control still shows the chosen level.
      const control = zoomControl(page);
      const shown = await control.evaluate((el) =>
        [el.getAttribute('aria-label') ?? '', el.textContent ?? '', (el as HTMLSelectElement).value ?? ''].join(' '),
      );
      expect(shown).toContain(String(percent));
    }
  });
});
