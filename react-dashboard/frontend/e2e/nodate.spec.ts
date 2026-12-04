import { test, expect } from '@playwright/test';
import { FIXTURES, goToBuild, openSectionPanel, uploadCsv } from './helpers';

/**
 * E2E-NODATE: tabular CSV without a date column must not hard-block Start
 * behind date-gated walk-forward CV.
 */
test.describe('E2E-NODATE', () => {
  test('upload tabular CSV and keep Start reachable', async ({ page }) => {
    await uploadCsv(page, FIXTURES.tabular);
    await goToBuild(page);

    const start = page.getByTestId('start-workflow');
    await expect(start).toBeVisible({ timeout: 30_000 });

    const title = ((await start.getAttribute('title')) || '').toLowerCase();
    expect(title).not.toMatch(/date column required|select a date|need.*date/);

    // Prefer an explicit no-date affordance when the split panel renders it.
    // The split panel lives behind the Guided-depth "Customise →" hatch.
    await openSectionPanel(page, 'split');
    const quickCheck = page.getByTestId('quick-check-no-date');
    const walkForwardHint = page.getByTestId('walk-forward-no-date-column');
    if ((await quickCheck.count()) + (await walkForwardHint.count()) > 0) {
      await expect(quickCheck.or(walkForwardHint).first()).toBeVisible();
    }

    // Start must be enabled for a configured tabular run (outcome auto-detected as y).
    await expect(start).toBeEnabled({ timeout: 15_000 });
  });
});
