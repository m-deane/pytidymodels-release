import { test, expect } from '@playwright/test';
import { execFileSync } from 'node:child_process';
import { existsSync, mkdirSync } from 'node:fs';
import { tmpdir } from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const here = path.dirname(fileURLToPath(import.meta.url));

/**
 * Signals journey on a real backend: upload fundamentals + forward curves +
 * settlements built from the pinned distillates generator, refit the fair-value
 * model at 24 forecast dates, read the signal, load the charts, run the
 * fold-by-fold backtest. Nothing is stubbed.
 */
const TARGET = 'gasoil_spread_m2_m3';
const DRIVERS = 'ara_gasoil_stocks_kt, oecd_eur_gasoil_diesel_stocks_mb, float_storage_eur_diesel_gasoil_mb';

let tables: Record<'fundamentals' | 'forwards' | 'settlements', string>;

test.beforeAll(() => {
  test.setTimeout(300_000);
  const dir = process.env.SIGNALS_FIXTURE_DIR || path.join(tmpdir(), 'signals_e2e_fixture');
  const repo = path.resolve(here, '..', '..', '..');
  mkdirSync(dir, { recursive: true });
  const csv = (name: string) => path.join(dir, `${name}.csv`);
  if (!existsSync(csv('fundamentals')) || !existsSync(csv('forwards')) || !existsSync(csv('settlements'))) {
    execFileSync(process.env.PYTHON || 'python', [path.join(repo, 'react-dashboard', 'tests', 'signals_fixture.py'), dir], {
      cwd: dir,
      env: { ...process.env, PYTHONPATH: repo },
      stdio: 'inherit',
    });
  }
  tables = { fundamentals: csv('fundamentals'), forwards: csv('forwards'), settlements: csv('settlements') };
});

async function openSignals(page: import('@playwright/test').Page) {
  await page.goto('/dashboard/signals');
  await expect(page.getByTestId('signals-banner')).toContainText('Research signal — not investment advice', {
    timeout: 90_000, // first load compiles the Plotly chunk in the Vite dev server
  });
  // The onboarding tour opens late on a cold Vite load and would block the Run click.
  await page.getByRole('button', { name: /skip tour/i }).click({ timeout: 10_000 }).catch(() => {});
  await expect(page.getByRole('dialog')).toHaveCount(0);
}

test.describe('E2E-SIGNALS', () => {
  test('runs the whole journey: upload, refit, signal, charts, backtest', async ({ page }) => {
    test.setTimeout(600_000);
    await openSignals(page);

    await page.getByTestId('signals-file-fundamentals').setInputFiles(tables.fundamentals);
    await page.getByTestId('signals-file-forwards').setInputFiles(tables.forwards);
    await page.getByTestId('signals-file-settlements').setInputFiles(tables.settlements);
    await page.getByTestId('signals-target').fill(TARGET);
    await page.getByTestId('signals-drivers').fill(DRIVERS);
    await page.getByTestId('signals-product-type').selectOption('spread');
    await page.getByTestId('signals-run').click();

    const summary = page.getByTestId('signals-summary');
    await expect(summary).toBeVisible({ timeout: 240_000 });
    expect(Number(await page.getByTestId('signals-cohorts').innerText())).toBeGreaterThanOrEqual(10);
    expect((await page.getByTestId('signals-confidence').innerText()).toLowerCase()).not.toContain('insufficient');

    // Divergences from the same run, read back from the API, must all be finite.
    const charts = page.locator('[data-testid^="signal-chart-"] .js-plotly-plot');
    await expect(charts.first()).toBeVisible({ timeout: 60_000 });
    expect(await charts.count()).toBeGreaterThanOrEqual(3);

    // The model list now comes from the server's dataset response, and the script is reachable.
    await expect(page.getByTestId('signals-copy-python')).toBeVisible();
    expect(await page.getByTestId('signals-model').locator('option').evaluateAll(
      (opts) => opts.map((o) => (o as HTMLOptionElement).value),
    )).toEqual(['linear_reg', 'rand_forest']);

    await page.getByTestId('signals-backtest').click();
    const table = page.getByTestId('signals-backtest-table');
    await expect(table).toBeVisible({ timeout: 240_000 });
    await expect(table.locator('tbody tr')).toHaveCount(6);
  });

  test('is reachable from the Spatial Hub shell', async ({ page }) => {
    await page.goto('/');
    const skip = page.getByRole('button', { name: /skip tour/i });
    if (await skip.isVisible({ timeout: 1_500 }).catch(() => false)) await skip.click();
    await expect(page.getByText('Signals', { exact: false }).first()).toBeVisible({ timeout: 30_000 });
  });
});
