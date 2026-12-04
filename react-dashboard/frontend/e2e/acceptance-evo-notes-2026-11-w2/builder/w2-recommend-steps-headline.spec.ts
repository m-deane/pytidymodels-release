import { test, expect } from '@playwright/test';
import { openBuilderWithPreem } from './builderSetup';

/**
 * W2 (Recipe section review): the Recipe section's "Recommend steps" button
 * shows recommendations.
 *
 * Today that button only opens the step library, the same as "Add step". The
 * recommendations appear after a second "Recommend steps" button inside the
 * library is pressed. Done when one press of the section's button asks the
 * backend for recommendations and lists them.
 */
test.describe('builder W2 recommend steps', () => {
  test('one press of "Recommend steps" lists the recommended steps', async ({ page }) => {
    test.setTimeout(180_000);
    await openBuilderWithPreem(page);

    let recommendRequests = 0;
    page.on('request', (request) => {
      if (request.url().includes('/recipes/recommend') && request.method() === 'POST') recommendRequests += 1;
    });

    await page.getByTestId('headline-recommend-steps').click();

    await expect
      .poll(() => recommendRequests, {
        message: 'pressing "Recommend steps" asks the backend for recommendations',
        timeout: 15_000,
      })
      .toBeGreaterThan(0);
    // preem.csv is a dated monthly series, so the engine returns tiered steps.
    await expect(page.getByText('Essential', { exact: true }).first()).toBeVisible({ timeout: 15_000 });
  });
});
