import { test, expect } from '@playwright/test';
import { FIXTURES, goToBuild, uploadCsv } from './helpers';

/**
 * E2E-CANCEL: start a run and cancel — UI must leave running state.
 */
test.describe('E2E-CANCEL', () => {
  test('cancel affordance appears after start and marks cancelled', async ({ page }) => {
    await uploadCsv(page, FIXTURES.tabular);
    await goToBuild(page);

    const start = page.getByTestId('start-workflow');
    await expect(start).toBeVisible({ timeout: 30_000 });
    await expect(start).toBeEnabled({ timeout: 15_000 });

    await start.click();
    const cancel = page.getByTestId('cancel-workflow');
    await expect(cancel).toBeVisible({ timeout: 15_000 });
    await cancel.click();

    // Hard-require a cancelled terminal affordance (badge text or status).
    await expect(page.getByText(/cancelled/i).first()).toBeVisible({
      timeout: 60_000,
    });
  });
});
