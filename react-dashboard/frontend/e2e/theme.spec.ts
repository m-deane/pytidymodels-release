import { expect, test } from '@playwright/test';

import { gotoStudioData } from './helpers';

function rgb(hex: string): string {
  const n = parseInt(hex.slice(1), 16);
  const r = (n >> 16) & 255;
  const g = (n >> 8) & 255;
  const b = n & 255;
  return `rgb(${r}, ${g}, ${b})`;
}

test.describe('theme presets', () => {
  test('light preset changes page and card colour, charts follow, bp persists', async ({ page }) => {
    await page.addInitScript(() => {
      if (sessionStorage.getItem('e2e-theme-seeded') === '1') return;
      sessionStorage.setItem('e2e-theme-seeded', '1');
      localStorage.setItem(
        'orbital-theme',
        JSON.stringify({ state: { theme: 'ayuemerald', goldHighlights: false }, version: 0 }),
      );
      localStorage.setItem(
        'theme-storage',
        JSON.stringify({ state: { theme: 'dark', presetId: 'dark', presetLocked: false }, version: 1 }),
      );
    });
    await gotoStudioData(page);

    const before = await page.evaluate(() => getComputedStyle(document.body).backgroundColor);
    await page.getByRole('button', { name: /colour palette/i }).click();
    await page.getByTestId('theme-preset-light').click();

    await expect.poll(async () => page.evaluate(() => getComputedStyle(document.body).backgroundColor)).toBe(rgb('#f8fafc'));
    await expect.poll(async () => page.evaluate(() => getComputedStyle(document.body).backgroundColor)).not.toBe(before);

    await expect.poll(async () =>
      page.evaluate(() => {
        const cards = [...document.querySelectorAll('div')].filter((el) => {
          const className = typeof el.className === 'string' ? el.className : '';
          return className.includes('--bg-secondary') && (el.textContent || '').includes('Data Preview');
        });
        cards.sort((a, b) => (a.textContent || '').length - (b.textContent || '').length);
        const card = cards[0];
        return card ? getComputedStyle(card).backgroundColor : 'missing';
      }),
    ).toBe(rgb('#ffffff'));

    await expect.poll(async () => page.getByTestId('chart-theme-probe').getAttribute('data-chart-accent')).toBe('#059669');

    await page.getByRole('button', { name: /colour palette/i }).click();
    await page.getByTestId('theme-preset-bp').click();
    await expect.poll(async () => page.evaluate(() => getComputedStyle(document.body).backgroundColor)).toBe(rgb('#f4f4f5'));
    await expect.poll(async () =>
      page.evaluate(() => getComputedStyle(document.documentElement).getPropertyValue('--chart-accent').trim()),
    ).toBe('#3f3f46');
    await expect.poll(async () => page.getByTestId('chart-theme-probe').getAttribute('data-chart-accent')).toBe('#3f3f46');

    await page.reload();
    await expect.poll(async () => page.evaluate(() => getComputedStyle(document.body).backgroundColor)).toBe(rgb('#f4f4f5'));
    await expect.poll(async () =>
      page.evaluate(() => document.documentElement.getAttribute('data-theme-preset')),
    ).toBe('bp');
  });
  test('a preset carries the status colours with it, in either order and across a reload', async ({ page }) => {
    const warning = () =>
      page.evaluate(() => getComputedStyle(document.documentElement).getPropertyValue('--warning').trim());
    const body = () => page.evaluate(() => getComputedStyle(document.body).backgroundColor);
    const trigger = page.getByRole('button', { name: /colour palette/i });
    const pick = async (testId: string) => {
      await trigger.click();
      await page.getByTestId(testId).click();
    };

    // (a) A fresh profile on the default dark palette, then the Light preset.
    await gotoStudioData(page);
    await pick('theme-preset-light');
    await expect.poll(body).toBe(rgb('#f8fafc'));
    // The light page gets the light amber, not the pale amber of the dark palette.
    await expect.poll(warning).toBe('#a15706');
    await expect(trigger).toHaveAccessibleName('Colour palette: Light');

    // (b) Light chosen in the Spatial Hub's palette, then the Dark preset.
    await trigger.click();
    await page.getByRole('menuitemradio', { name: 'Light', exact: true }).first().click();
    await expect.poll(warning).toBe('#a15706');
    await pick('theme-preset-dark');
    await expect.poll(body).toBe(rgb('#0f172a'));
    await expect.poll(warning).not.toBe('#a15706');
    await expect(trigger).toHaveAccessibleName('Colour palette: Dark');
    const darkWarning = await warning();

    await page.reload();
    await expect.poll(body).toBe(rgb('#0f172a'));
    await expect.poll(warning).toBe(darkWarning);
    await expect(page.getByRole('button', { name: /colour palette/i })).toHaveAccessibleName(
      'Colour palette: Dark',
    );
  });
});
