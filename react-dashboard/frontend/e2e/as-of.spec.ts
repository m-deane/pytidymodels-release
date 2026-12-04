import { expect, test } from '@playwright/test';

const tabs = [
  '/workflow/data',
  '/workflow/build',
  '/dashboard/details',
  '/dashboard/comparison',
  '/dashboard/tuning',
  '/dashboard/forecast',
  '/dashboard/whatif',
];

test('as-of badge stays on every tab', async ({ page }) => {
  await page.addInitScript(() => {
    localStorage.setItem(
      'workflow-storage',
      JSON.stringify({
        state: {
          dataConfig: {
            asOf: {
              vintageColumn: 'as_of_date',
              asOfDate: '2024-06-30',
              selection: 'latest',
            },
          },
        },
        version: 0,
      }),
    );
    localStorage.setItem(
      'onboarding-storage',
      JSON.stringify({ state: { hasSeenWizard: true, showWizard: false }, version: 0 }),
    );
  });

  for (const path of tabs) {
    await page.goto(path);
    await expect(page.getByTestId('as-of-badge')).toHaveText('As of 2024-06-30');
  }
});
