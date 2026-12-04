import { test, expect } from '@playwright/test';
import { openBuilderWithPreem, openSectionPanel, section } from './builderSetup';

/**
 * W8 (Execute advanced options review): the metric and execution options are
 * one disclosure deep.
 *
 * Today, from a freshly loaded builder, the Metrics tab sits behind three
 * nested disclosures in the Execute section: "Customise", then "Metrics,
 * fitting & execution options", then a second "Advanced" button inside the
 * block that the previous button just opened. Done when opening the Execute
 * panel and its "Metrics, fitting & execution options" block shows the Metrics
 * and Execution tabs, with no further "Advanced" button in between.
 */
test.describe('builder W8 execute advanced options', () => {
  test('the Metrics tab is usable once the options block is open', async ({ page }) => {
    test.setTimeout(180_000);
    await openBuilderWithPreem(page);

    const execute = section(page, 'execute');
    await openSectionPanel(page, 'execute');
    const options = execute.getByRole('button', { name: /metrics, fitting & execution options/i });
    if (await options.isVisible({ timeout: 3_000 }).catch(() => false)) {
      if ((await options.getAttribute('aria-expanded')) !== 'true') await options.click();
    }

    // Role queries skip collapsed (inert, aria-hidden) blocks, so a tab that
    // still needs another button pressed is not found here.
    const metricsTab = execute.getByRole('tab', { name: /metrics configuration/i });
    await expect(metricsTab, 'the Metrics tab is still inside a collapsed block').toBeVisible({ timeout: 10_000 });
    await metricsTab.scrollIntoViewIfNeeded();
    await expect(metricsTab).toBeInViewport();
    await expect(execute.getByRole('tab', { name: /execution configuration/i })).toBeInViewport();

    await expect(execute.getByRole('button', { name: /^advanced\s*▸?$/i })).toHaveCount(0);
  });
});
