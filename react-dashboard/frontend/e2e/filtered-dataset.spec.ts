import { expect, test } from '@playwright/test';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { uploadCsv } from './helpers';

const fixture = path.join(path.dirname(fileURLToPath(import.meta.url)), 'fixtures', 'panel_roles.csv');

test('filtered dataset keeps roles and Save as lists the named copy', async ({ page }) => {
  await uploadCsv(page, fixture);

  await page.getByRole('combobox', { name: 'Role for column date' }).selectOption('date');
  await page.getByRole('combobox', { name: 'Role for column sales' }).selectOption('outcome');
  await page.getByRole('combobox', { name: 'Role for column region' }).selectOption('group');
  await page.getByRole('combobox', { name: 'Role for column promo' }).selectOption('exclude');

  // Upload auto-detect toasts when the parent has no roles. Clear that
  // notice so the assertion below is about the filtered copy, which must
  // not auto-detect again. A force-click with the default timeout races
  // the toast's exit animation and waits out the whole test once the
  // button unmounts, so bound each click and then wait for the text.
  const grouped = page.getByText('Grouped data detected');
  const dismiss = page.getByRole('button', { name: 'Dismiss notification' });
  for (let i = 0; i < 5; i += 1) {
    const button = dismiss.first();
    if (!(await button.isVisible().catch(() => false))) break;
    await button.click({ force: true, timeout: 2_000 }).catch(() => undefined);
  }
  await expect(grouped).toHaveCount(0, { timeout: 10_000 });

  await page.getByRole('button', { name: /West/ }).click();
  await page.getByRole('button', { name: 'Create filtered dataset' }).click();

  await expect(page.getByText('Filtered dataset created')).toBeVisible({ timeout: 30_000 });
  await expect(page.getByText('Grouped data detected')).toHaveCount(0);
  await expect(page.getByRole('combobox', { name: 'Role for column promo' })).toHaveCount(0);
  await expect(page.getByRole('combobox', { name: 'Role for column sales' })).toHaveValue('outcome');
  await expect(page.getByRole('combobox', { name: 'Role for column date' })).toHaveValue('date');
  await expect(page.getByRole('combobox', { name: 'Role for column region' })).toHaveValue('group');
  await expect(page.getByRole('combobox', { name: 'Role for column price' })).toHaveValue('predictor');

  await page.getByRole('button', { name: 'Save as…' }).click();
  await page.getByLabel('Saved dataset name').fill('sales_north_south');
  await page.getByRole('button', { name: 'Save copy' }).click();

  await page.getByText('Dataset library').click();
  await expect(page.getByText('sales_north_south', { exact: true })).toBeVisible({ timeout: 15_000 });
  const roleLine = page.locator('[data-testid^="saved-roles-"]');
  await expect(roleLine).toContainText('date=date');
  await expect(roleLine).toContainText('outcome=sales');
  await expect(roleLine).toContainText('group=region');
  await expect(roleLine).toContainText('predictor=price');
  await expect(roleLine).not.toContainText('promo');
});
