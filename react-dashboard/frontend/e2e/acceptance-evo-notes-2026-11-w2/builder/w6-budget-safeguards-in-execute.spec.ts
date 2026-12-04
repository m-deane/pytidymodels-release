import { test, expect } from '@playwright/test';
import { openBuilderWithPreem, section } from './builderSetup';

/**
 * W6: "Move budget + safeguards section to always displayed and move to
 * Execute tab."
 *
 * Today "Budget & safeguards" sits in the Tuning section and appears only
 * while tuning is on with a parameter marked to tune; its Max Model Fits and
 * Max Grid Size inputs are inside a collapsed "Safeguard limits" disclosure.
 * Done when a freshly loaded builder (tuning off, nothing opened) shows the
 * group and both limits in the Execute section.
 */
test.describe('builder W6 budget and safeguards', () => {
  test('the Execute section shows Budget & safeguards without opening anything', async ({ page }) => {
    test.setTimeout(180_000);
    await openBuilderWithPreem(page);

    const execute = section(page, 'execute');
    await execute.scrollIntoViewIfNeeded();
    await expect(execute.getByText('Budget & safeguards', { exact: true })).toBeVisible({ timeout: 10_000 });
    await expect(execute.getByRole('spinbutton', { name: /maximum total model fits/i })).toBeVisible();
    await expect(execute.getByRole('spinbutton', { name: /maximum grid size/i })).toBeVisible();

    // The limits keep their stored defaults after the move.
    await expect(execute.getByRole('spinbutton', { name: /maximum total model fits/i })).toHaveValue('100');
    await expect(execute.getByRole('spinbutton', { name: /maximum grid size/i })).toHaveValue('50');

    await expect(section(page, 'tuning').getByText('Budget & safeguards', { exact: true })).toHaveCount(0);
  });
});
