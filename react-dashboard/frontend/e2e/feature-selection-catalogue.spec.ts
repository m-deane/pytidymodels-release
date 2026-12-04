import { mkdirSync } from 'node:fs';
import path from 'node:path';
import { test, expect } from '@playwright/test';
import { FIXTURES, goToBuild, openSectionPanel, uploadCsv } from './helpers';

/**
 * R13: the step library browses the feature-selection catalogue and can add
 * a step the studio already exposes.
 */
test.describe('E2E-FEATURE-SELECTION-CATALOGUE', () => {
  test('catalogue lists step_zv and adds it', async ({ page }) => {
    test.setTimeout(120_000);
    await uploadCsv(page, FIXTURES.tabular);
    await goToBuild(page);
    await openSectionPanel(page, 'recipe');
    await page.getByTestId('toolbar-add-step').click();
    await page.getByRole('button', { name: 'Feature-selection catalogue' }).click();
    const catalogue = page.getByTestId('feature-selection-catalogue');
    await expect(catalogue).toBeVisible();
    await catalogue.getByLabel('Filter feature-selection catalogue').fill('step_zv');
    await expect(catalogue.getByRole('button', { name: 'Add step_zv' })).toBeEnabled();

    const artifactDir = path.join(process.cwd(), 'e2e', 'artifacts');
    mkdirSync(artifactDir, { recursive: true });
    await page.screenshot({
      path: path.join(artifactDir, 'feature-selection-catalogue.png'),
      fullPage: true,
    });

    await catalogue.getByRole('button', { name: 'Add step_zv' }).click();
    await expect(page.getByRole('button', { name: /Remove .*step/i }).first()).toBeVisible();
  });
});
