import { test, expect } from '@playwright/test';
import { addStepFromLibrary, isCovered, openBuilderWithPreem, realClick } from './builderSetup';

/**
 * W3: "Double click to remove recipe."
 *
 * Today, right after steps are added from the step library, removing one takes
 * two clicks. The library is still open and sits in the page flow above the
 * pipeline; the first press on a step's Remove button closes the library, the
 * pipeline jumps up by the library's height, and the click lands on nothing.
 * Done when one click on a Remove button the user can see removes the step.
 */

test.describe('builder W3 remove a recipe step', () => {
  test.use({ viewport: { width: 1440, height: 900 } });

  test('one click on Remove removes a step just added from the library', async ({ page }) => {
    test.setTimeout(180_000);
    await openBuilderWithPreem(page);

    await addStepFromLibrary(page, /Mean Imputation/);
    await addStepFromLibrary(page, /Median Imputation/);
    const cards = page.getByTestId('recipe-step-card');
    await expect(cards).toHaveCount(2);

    // The library stays open after an insert. If it is drawn over the pipeline
    // the user has to close it first; that is not the click under test.
    const remove = page.getByRole('button', { name: 'Remove Mean Imputation step' });
    if (await isCovered(page, remove)) {
      await page.getByRole('button', { name: 'Close step library' }).click();
      await expect(page.getByTestId('step-library-palette')).toHaveCount(0);
    }

    await realClick(page, remove);

    await expect(cards).toHaveCount(1, { timeout: 5_000 });
    await expect(page.getByRole('button', { name: 'Remove Median Imputation step' })).toBeVisible();
  });
});
