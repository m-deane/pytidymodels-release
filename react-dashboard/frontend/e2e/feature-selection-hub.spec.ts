import { test, expect, type Page } from '@playwright/test';
import { mkdtempSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import path from 'node:path';

/**
 * Feature Selection page reached through the SPATIAL HUB ('/') on the real backend: nothing is stubbed. A seeded CSV
 * (2 informative columns, noise, 1 constant, 1 collinear pair, numeric outcome y)
 * is uploaded, profiled, run through two catalogue steps, and read back.
 *
 * Tables and key controls are located through the data-testid attributes in
 * src/features/featureSelection/*.tsx (fs-results-table, fs-consensus-table,
 * fs-eda-columns, fs-eda-missingness, fs-export-csv, fs-run, fs-outcome-select).
 * The `noise` column has every 20th value missing (10 of 200 = 5%), so the
 * missingness panel has something to report; step_vif drops those incomplete
 * rows (190 remain) and step_select_variance_threshold ignores NaN.
 */
const VARIANCE = 'step_select_variance_threshold';
const VIF = 'step_vif';
const MISSING_EVERY = 20; // 5% of rows blank in the `noise` column

/** Deterministic uniform [0,1) stream (mulberry32) so the fixture is reproducible. */
function rng(seed: number) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function buildCsv(n = 200): string {
  const u = rng(20261027);
  const norm = () => {
    const a = Math.max(u(), 1e-12);
    return Math.sqrt(-2 * Math.log(a)) * Math.cos(2 * Math.PI * u());
  };
  const rows = ['x1,x2,noise,const,x1_copy,y'];
  for (let i = 0; i < n; i++) {
    const x1 = norm();
    const x2 = norm();
    const noise = norm();
    const x1Copy = 2 * x1 + 0.01 * norm(); // near-perfectly collinear with x1
    const y = 3 * x1 - 2 * x2 + 0.5 * norm();
    const cells = [x1, x2, noise, 1, x1Copy, y].map((v) => v.toFixed(6));
    if (i % MISSING_EVERY === MISSING_EVERY - 1) cells[2] = ''; // blank CSV cell -> NaN
    rows.push(cells.join(','));
  }
  return rows.join('\n') + '\n';
}

let csvPath: string;

test.beforeAll(() => {
  const dir = mkdtempSync(path.join(tmpdir(), 'fs_e2e_'));
  csvPath = path.join(dir, 'feature_selection_fixture.csv');
  writeFileSync(csvPath, buildCsv());
});

// The getting-started tour can open late (after the first upload) and then covers
// the page, so dismiss it whenever it is visible rather than only once at load.
async function dismissTour(page: Page) {
  const skip = page.getByRole('button', { name: /skip tour/i });
  if (await skip.isVisible({ timeout: 1_500 }).catch(() => false)) await skip.click();
}

async function openViaHub(page: Page) {
  // The welcome wizard opens ~500ms after first paint and covers hub stations.
  // A 1.5s dismiss races hydration; seed the same flag the other hub specs use.
  await page.addInitScript(() => {
    localStorage.setItem(
      'onboarding-storage',
      JSON.stringify({
        state: { hasSeenWizard: true, completedMilestones: [], dismissedTooltips: [] },
        version: 0,
      }),
    );
  });
  await page.goto('/');
  await dismissTour(page);
  // Hub overview: the Explore band lists a station button per Explore section.
  const station = page
    .getByRole('region', { name: 'Explore stations' })
    .getByRole('button', { name: /Feature Selection/ });
  await expect(station).toBeVisible({ timeout: 90_000 });
  await station.click();
  await dismissTour(page);
  // Focus mode: SectionSurface h1 (title case) and the page's own h1 (sentence case).
  await expect(page.getByRole('region', { name: 'Feature Selection workspace' })).toBeVisible({
    timeout: 90_000,
  });
  await expect(page.getByRole('heading', { name: 'Feature selection', level: 2, exact: true })).toBeVisible({
    timeout: 90_000,
  });
  // The hub keeps the root URL; it must not have bounced to a classic route.
  expect(new URL(page.url()).pathname).not.toMatch(/^\/(workflow|dashboard|exploration|classic)/);
}

test.describe('E2E-FEATURE-SELECTION-HUB', () => {
  test('hub navigation, upload, run two methods, results, round trip', async ({ page }) => {
    test.setTimeout(300_000);
    await openViaHub(page);

    await page.locator('#fs-upload').setInputFiles(csvPath);
    await expect(page.getByTestId('fs-outcome-select').locator('option', { hasText: /^y$/ })).toHaveCount(1, {
      timeout: 60_000,
    });
    await page.getByTestId('fs-outcome-select').selectOption('y');

    await dismissTour(page);
    const search = page.getByLabel('Search methods');
    await search.fill(VARIANCE);
    await page.getByLabel(`Select ${VARIANCE}`).check();
    await search.fill(VIF);
    await page.getByLabel(`Select ${VIF}`).check();

    const run = page.getByTestId('fs-run');
    await expect(run).toHaveText(/^Run 2 methods$/);
    await expect(run).toBeEnabled();
    await run.click();

    const results = page.getByTestId('fs-results-table');
    const varRow = results.getByRole('row').filter({ hasText: VARIANCE });
    const vifRow = results.getByRole('row').filter({ hasText: VIF });
    await expect(varRow).toBeVisible({ timeout: 240_000 });
    await expect(vifRow).toBeVisible();
    await expect(varRow).toContainText(/ok/i);
    await expect(vifRow).toContainText(/ok/i);
    await expect(page.getByTestId('fs-consensus-table')).toBeVisible();

    // Navigate to a sibling hub station and back: the page must stay usable.
    const jump = page.getByRole('navigation', { name: 'Explore stations' });
    const other = jump.getByRole('button').filter({ hasNotText: /Feature Selection/ }).first();
    await other.click();
    await expect(page.getByRole('region', { name: 'Feature Selection workspace' })).toHaveCount(0);
    await jump.getByRole('button', { name: /Feature Selection/ }).click();
    await expect(page.getByRole('region', { name: 'Feature Selection workspace' })).toBeVisible();
    await expect(page.getByRole('heading', { name: 'Feature selection', level: 2, exact: true })).toBeVisible();
    await expect(page.getByTestId('fs-outcome-select')).toBeVisible();
    await expect(page.getByLabel('Search methods')).toBeEnabled();

    // The focused station is mirrored into the URL and survives a reload.
    expect(page.url()).toContain('section=featureSelection');
    await page.reload();
    await dismissTour(page);
    await expect(page.getByRole('heading', { name: 'Feature selection', level: 2, exact: true })).toBeVisible({
      timeout: 90_000,
    });

    // Escape returns to the hub overview and the station can be reopened.
    await page.keyboard.press('Escape');
    await expect(
      page.getByRole('region', { name: 'Explore stations' }).getByRole('button', { name: /Feature Selection/ }),
    ).toBeVisible();
  });
});
