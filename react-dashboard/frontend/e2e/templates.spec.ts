import { mkdirSync } from 'node:fs';
import path from 'node:path';
import { test, expect } from '@playwright/test';
import { FIXTURES, goToBuild, uploadCsv } from './helpers';

/**
 * R15: one click applies the Core tabular template to the model list.
 */
test.describe('E2E-TEMPLATES', () => {
  test('Core tabular template populates models and the normalise step', async ({ page }) => {
    await uploadCsv(page, FIXTURES.tabular);
    await goToBuild(page);

    await page.getByRole('button', { name: 'Show workflow templates' }).click();
    await page.getByRole('option', { name: /Preview Core tabular template/i }).click();
    await expect(page.getByTestId('template-library-status')).toContainText('linear_reg', {
      timeout: 30_000,
    });
    const artifactDir = path.join(process.cwd(), 'e2e', 'artifacts');
    mkdirSync(artifactDir, { recursive: true });
    await page.screenshot({
      path: path.join(artifactDir, 'workflow-templates.png'),
      fullPage: true,
    });
    await page.getByRole('button', { name: 'Apply Core tabular template' }).click();
    await page.getByRole('button', { name: 'Replace' }).click();

    const models = page.getByTestId('model-headline');
    await expect(models.getByRole('switch', { name: 'Disable Linear Regression' })).toBeVisible();
    await expect(models.getByRole('switch', { name: 'Disable XGBoost' })).toBeVisible();
    await expect(models.getByRole('switch', { name: 'Disable RuleFit' })).toBeVisible();
    await expect(page.getByTestId('recipe-headline').getByRole('button', { name: 'Edit Normalize step' })).toBeVisible();
  });
});
