import { test, expect } from '@playwright/test';

/**
 * Partial residual panels plot the points returned by
 * POST /api/results/partial-residuals. The stub is the shared helper's shape.
 */
test.describe('compare partial residuals', () => {
  test('shows one panel per selected linear model for term price', async ({ page }) => {
    const panels = [
      {
        model_id: 'linear',
        term: 'price',
        split: 'train',
        n: 2,
        n_available: 2,
        sampled: false,
        terms: ['price', 'promo'],
        error: null,
        points: [
          { x: 1, partial_residual: 4, component: 3 },
          { x: 2, partial_residual: 7, component: 6 },
        ],
        smoother_x: [1, 2],
        smoother_y: [4, 7],
      },
      {
        model_id: 'ridge',
        term: 'price',
        split: 'train',
        n: 2,
        n_available: 2,
        sampled: false,
        terms: ['price', 'promo'],
        error: null,
        points: [
          { x: 1, partial_residual: 1.5, component: 1 },
          { x: 2, partial_residual: 3.5, component: 2 },
        ],
        smoother_x: [1, 2],
        smoother_y: [1.5, 3.5],
      },
    ];

    await page.route('**/api/whatif/features/**', async (route) => {
      await route.fulfill({
        status: 200,
        contentType: 'application/json',
        body: JSON.stringify({
          features: [{ name: 'price', type: 'numeric', min: 1, max: 2, mean: 1.5, available: true }],
          outcome: 'sales',
          date_column: null,
          model_id: 'linear',
          available_groups: [],
        }),
      });
    });
    await page.route('**/api/whatif/profiler', async (route) => {
      await route.fulfill({
        status: 200,
        contentType: 'application/json',
        body: JSON.stringify({ feature: 'price', curves: [] }),
      });
    });
    await page.route('**/api/results/partial-residuals', async (route) => {
      await route.fulfill({
        status: 200,
        contentType: 'application/json',
        body: JSON.stringify({ term: 'price', split: 'train', panels }),
      });
    });

    await page.addInitScript(() => {
      localStorage.setItem(
        'onboarding-storage',
        JSON.stringify({ state: { hasSeenWizard: true, showWizard: false }, version: 0 }),
      );
    });
    await page.goto('/dashboard/comparison');
    await expect(page.getByRole('heading', { name: 'No run loaded' })).toBeVisible({ timeout: 30_000 });

    await page.evaluate(() => {
      const seed = (window as unknown as { __seedComparisonResult?: (result: unknown) => void })
        .__seedComparisonResult;
      if (!seed) throw new Error('comparison seed hook is missing');
      seed({
        id: 'e2e-partial',
        name: 'e2e',
        timestamp: new Date(),
        jobId: 'job-e2e',
        isImported: false,
        outputs: [],
        coefficients: [],
        stats: [],
        modelStats: [
          {
            model_id: 'a | linear',
            model: 'Linear price',
            wflow_id: 'linear',
            test_rmse: 1,
            test_rsq: 0.9,
          },
          {
            model_id: 'b | ridge',
            model: 'Ridge price',
            wflow_id: 'ridge',
            test_rmse: 1.2,
            test_rsq: 0.8,
          },
        ],
        config: { cvFolds: 0, tuningMethod: 'none', metrics: ['rmse'] },
        filterOptions: {
          workflows: [],
          groups: [],
          models: ['linear', 'ridge'],
          modelTypes: [],
          modelGroups: [],
          splits: ['train', 'test'],
          years: [],
          months: [],
        },
      });
    });

    await page.getByRole('button', { name: 'Select All' }).first().click();
    await page.getByRole('button', { name: 'Partial residuals' }).click();

    const rendered = page.getByTestId('partial-residual-panel');
    await expect(rendered).toHaveCount(2, { timeout: 15_000 });
    await expect(rendered.nth(0)).toHaveAttribute('data-split', 'train');
    await expect(rendered.nth(0)).toHaveAttribute('data-n', '2');
    await expect(rendered.nth(0)).toHaveAttribute('data-points', JSON.stringify(panels[0].points));
    await expect(rendered.nth(1)).toHaveAttribute('data-points', JSON.stringify(panels[1].points));
    await expect(page.getByRole('combobox', { name: 'Term' })).toHaveValue('price');
  });
});
