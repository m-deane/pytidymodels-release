import { readFileSync } from 'node:fs';
import { test, expect, type Page } from '@playwright/test';

/**
 * The Recipes page with no dataset loaded: build a recipe, read its Python,
 * save a template and export it, at a desktop (1440 x 900) and a phone
 * (390 x 844) width, in the classic shell (/recipes) and the default Spatial
 * Hub (/?section=recipes). Real backend and frontend; nothing is uploaded.
 */

async function openRecipes(page: Page, url: string) {
  await page.addInitScript(() => {
    try {
      localStorage.setItem(
        'onboarding-storage',
        JSON.stringify({
          state: { hasSeenWizard: true, showWizard: false, completedMilestones: [], dismissedTooltips: [] },
          version: 0,
        }),
      );
    } catch {
      /* storage unavailable */
    }
  });
  await page.goto(url);
  await expect(page.getByTestId('recipes-page')).toBeVisible({ timeout: 90_000 });
  const skip = page.getByRole('button', { name: /skip tour/i });
  if (await skip.isVisible({ timeout: 1_500 }).catch(() => false)) await skip.click();
  await expect(page.getByTestId('recipe-studio')).toBeVisible({ timeout: 30_000 });
}

/** Pixels the page can be scrolled sideways (0 = no horizontal overflow). */
async function sidewaysScroll(page: Page): Promise<number> {
  return page.evaluate(() => {
    const root = document.scrollingElement ?? document.documentElement;
    const main = document.querySelector('main');
    return Math.max(
      root.scrollWidth - root.clientWidth,
      main ? main.scrollWidth - main.clientWidth : 0,
    );
  });
}

test.describe('Recipes page', () => {
  test('builds a recipe, shows its code, saves and exports a template with no dataset', async ({ page }) => {
    await page.setViewportSize({ width: 1440, height: 900 });
    await openRecipes(page, '/recipes');

    // No dataset: the page says so, links to the Data tab, and the builder works.
    await expect(page.getByTestId('recipes-no-dataset')).toContainText('No dataset is loaded');
    await expect(page.getByTestId('recipes-go-to-data')).toBeVisible();
    await expect(page.getByTestId('recipe-preview')).toBeDisabled();

    // Two steps, added from the builder's own toolbar.
    await page.getByTestId('toolbar-quick-add-step_lag').click();
    await page.getByTestId('toolbar-quick-add-step_rolling').click();
    const code = page.getByTestId('recipes-code');
    await expect(code).toContainText('.step_lag(');
    await expect(code).toContainText('.step_rolling(');
    await expect(code).toContainText('from py_recipes import Recipe');

    // The builder's recipes are untouched: its stored recipe has no steps.
    const builderSteps = await page.evaluate(() => {
      const raw = localStorage.getItem('workflow-storage');
      const recipes = raw ? (JSON.parse(raw).state?.recipes ?? []) : [];
      return recipes.reduce((n: number, r: { steps: unknown[] }) => n + r.steps.length, 0);
    });
    expect(builderSteps).toBe(0);

    // Save the recipe as a template.
    await page.getByTestId('toolbar-save-template').click();
    await page.getByTestId('recipe-save-template-input').fill('E2E lags');
    await page.getByTestId('recipe-save-template-confirm').click();
    await expect(page.getByTestId('recipes-template-counts')).toContainText('1 recipe templates');

    // Export it: the file holds that template and both steps.
    const templates = page.getByRole('region', { name: 'Templates' });
    const downloadPromise = page.waitForEvent('download');
    await templates.getByTestId('templates-export').click();
    const download = await downloadPromise;
    expect(download.suggestedFilename()).toMatch(/^py-tidymodels-templates-\d{4}-\d{2}-\d{2}\.json$/);
    const file = JSON.parse(readFileSync(await download.path(), 'utf8'));
    expect(file.format).toBe('py-tidymodels-templates');
    expect(file.templates).toHaveLength(1);
    expect(file.templates[0].type).toBe('recipe');
    expect(file.templates[0].name).toBe('E2E lags');
    expect(file.templates[0].steps.map((s: { type: string }) => s.type)).toEqual([
      'step_lag',
      'step_rolling',
    ]);
    await expect(templates.getByTestId('templates-transfer-result')).toContainText('Exported 1 template.');

    // No sideways page scroll at desktop or phone width.
    expect(await sidewaysScroll(page)).toBeLessThanOrEqual(1);
    // Close the step's settings first: on a phone they open as a sheet over the page.
    await page.getByRole('button', { name: 'Close inspector' }).first().click();
    await page.setViewportSize({ width: 390, height: 844 });
    await expect(page.getByTestId('recipes-code')).toContainText('.step_rolling(');
    await expect.poll(() => sidewaysScroll(page)).toBeLessThanOrEqual(1);

    // The grid expands into page recipes at phone width too.
    await page.getByTestId('recipe-grid-generate').click();
    await page.getByTestId('recipe-grid-apply').click();
    await expect(page.getByTestId('recipes-grid-note')).toContainText('Added 2 recipes');
    await expect.poll(() => sidewaysScroll(page)).toBeLessThanOrEqual(1);
  });

  for (const width of [1440, 390]) {
    test(`opens in the Spatial Hub at ${width}px without sideways scroll`, async ({ page }) => {
      await page.setViewportSize({ width, height: width === 390 ? 844 : 900 });
      await openRecipes(page, '/?section=recipes');
      await expect(page.getByRole('heading', { name: 'Recipes', level: 2, exact: true })).toBeVisible();
      await page.getByTestId('toolbar-quick-add-step_lag').click();
      await expect(page.getByTestId('recipes-code')).toContainText('.step_lag(');
      await expect.poll(() => sidewaysScroll(page)).toBeLessThanOrEqual(1);
    });
  }
});
