import { expect, test } from '@playwright/test';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { uploadCsv } from './helpers';

const fixture = path.join(path.dirname(fileURLToPath(import.meta.url)), 'fixtures', 'staggered_groups.csv');

test('trim to common start shows server row and group counts', async ({ page }) => {
  await uploadCsv(page, fixture);

  await page.getByRole('combobox', { name: 'Role for column date' }).selectOption('date');
  await page.getByRole('combobox', { name: 'Role for column region' }).selectOption('group');
  await page.getByRole('combobox', { name: 'Role for column sales' }).selectOption('outcome');

  await page.getByRole('checkbox', { name: 'Trim all groups to latest common start' }).check();

  const summary = page.getByTestId('date-window-summary');
  await expect(summary).toContainText('Rows 19 → 14', { timeout: 30_000 });
  await expect(summary).toContainText('Groups 2 → 2');
  await expect(summary).toContainText('Common start 2020-06-01');
});
