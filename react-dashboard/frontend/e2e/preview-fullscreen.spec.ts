import { expect, test } from '@playwright/test';
import { FIXTURES, uploadCsv } from './helpers';

test('data preview fullscreen opens and Escape closes it', async ({ page }) => {
  await uploadCsv(page, FIXTURES.miniTs);
  await page.getByRole('button', { name: 'Expand data preview' }).click();
  const dialog = page.getByRole('dialog', { name: 'Data preview' });
  await expect(dialog).toBeVisible();
  await page.keyboard.press('Escape');
  await expect(dialog).toBeHidden();
  await expect(page.getByText('Data Preview')).toBeVisible();
});
