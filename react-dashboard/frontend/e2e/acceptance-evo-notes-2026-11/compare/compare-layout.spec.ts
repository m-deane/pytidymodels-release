import { expect, test } from '@playwright/test';
import { openComparison, runNestedRefinery, topOf } from './compareRun';

/**
 * Compare tab layout on a real nested run (refinery_margins.csv, Algeria +
 * Denmark, linear_reg + rand_forest):
 *
 * K1  "Filters & Options" is the first panel of the Comparison sub-tab.
 * K3  "Metrics & Ranking" and "Variable Filters" follow it, above the charts.
 * K5  the Parallel Coordinates panel is gone.
 * K6  the nested "Residual stage" panel is gone.
 */
test.describe('compare layout', () => {
  let jobId = '';

  test.beforeAll(async ({ request }) => {
    test.setTimeout(400_000);
    jobId = await runNestedRefinery(request);
  });

  test('K1 filters and options sits above every comparison panel', async ({ page }) => {
    await openComparison(page, jobId);
    const filters = await topOf(page, 'Filters & Options');
    const series = await topOf(page, 'Model Comparison (Time Series)');
    const summary = await topOf(page, 'Summary Statistics');
    expect(filters, 'Filters & Options panel is not rendered').not.toBeNull();
    expect(series).not.toBeNull();
    expect(summary).not.toBeNull();
    expect(filters!, 'Filters & Options must sit above the time-series chart').toBeLessThan(series!);
    expect(filters!, 'Filters & Options must sit above Summary Statistics').toBeLessThan(summary!);
  });

  test('K3 metrics and ranking then variable filters sit directly below filters', async ({ page }) => {
    await openComparison(page, jobId);
    const filters = await topOf(page, 'Filters & Options');
    const ranking = await topOf(page, 'Metrics & Ranking');
    const variables = await topOf(page, 'Variable Filters');
    const series = await topOf(page, 'Model Comparison (Time Series)');
    const summary = await topOf(page, 'Summary Statistics');
    for (const [name, v] of Object.entries({ filters, ranking, variables, series, summary })) {
      expect(v, `${name} panel is not rendered`).not.toBeNull();
    }
    expect(ranking!).toBeGreaterThan(filters!);
    expect(variables!).toBeGreaterThan(ranking!);
    expect(variables!, 'Variable Filters must sit above the time-series chart').toBeLessThan(series!);
    expect(variables!, 'Variable Filters must sit above Summary Statistics').toBeLessThan(summary!);
  });

  test('K5 the parallel coordinates panel is not shown', async ({ page }) => {
    await openComparison(page, jobId);
    // Two models x two countries: the old panel rendered for >= 2 ranked rows.
    await expect(page.getByText('Metrics by Aggregation', { exact: true })).toBeVisible();
    await expect(page.getByText('Parallel Coordinates', { exact: true })).toHaveCount(0);
  });

  test('K6 the residual stage panel is not shown on a nested run', async ({ page }) => {
    await openComparison(page, jobId);
    await expect(page.getByText('Metrics by Aggregation', { exact: true })).toBeVisible();
    await expect(page.getByText(/Residual stage/i)).toHaveCount(0);
    await expect(page.getByRole('button', { name: /Fit residuals/i })).toHaveCount(0);
  });
});
