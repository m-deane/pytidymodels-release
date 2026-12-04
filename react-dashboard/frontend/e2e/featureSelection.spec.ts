import { test, expect, type Page } from '@playwright/test';
import { mkdirSync, mkdtempSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import path from 'node:path';

/**
 * Feature Selection page on the real backend: nothing is stubbed. A seeded CSV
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

async function openPage(page: Page) {
  await page.goto('/feature-selection');
  const skip = page.getByRole('button', { name: /skip tour/i });
  if (await skip.isVisible({ timeout: 1_500 }).catch(() => false)) await skip.click();
  await expect(page.getByRole('heading', { name: 'Feature selection', level: 2 })).toBeVisible({
    timeout: 90_000,
  });
}

test.describe('E2E-FEATURE-SELECTION-PAGE', () => {
  test('upload, profile, run two methods, read results and consensus', async ({ page }) => {
    test.setTimeout(300_000);
    await openPage(page);

    // Upload and profile.
    await page.locator('#fs-upload').setInputFiles(csvPath);
    // The dataset name also appears inside a hidden <option>, so wait on the
    // outcome select instead: it only offers the fixture's columns once profiled.
    await expect(page.getByTestId('fs-outcome-select').locator('option', { hasText: /^y$/ })).toHaveCount(1, {
      timeout: 60_000,
    });
    await page.getByTestId('fs-outcome-select').selectOption('y');

    // EDA: the constant column has exactly one unique value; missingness panel is rendered.
    const edaColumns = page.getByTestId('fs-eda-columns');
    const constRow = edaColumns.getByRole('row').filter({ has: page.getByRole('cell', { name: 'const', exact: true }) });
    await expect(constRow).toBeVisible({ timeout: 60_000 });
    await expect(constRow.getByRole('cell').nth(3)).toHaveText('1');
    const noiseRow = edaColumns.getByRole('row').filter({ has: page.getByRole('cell', { name: 'noise', exact: true }) });
    await expect(noiseRow).toContainText('5%'); // 10 blank cells out of 200
    const missingness = page.getByTestId('fs-eda-missingness');
    await expect(missingness).toBeVisible();
    await expect(missingness).toContainText('Missingness');
    await expect(missingness).not.toContainText('No missing values in any column.');

    // Methods.
    await dismissTour(page);
    // Filter to one step at a time so the checkbox is not deep in the ~78-row list.
    const search = page.getByLabel('Search methods');
    await search.fill(VARIANCE);
    await page.getByLabel(`Select ${VARIANCE}`).check();
    await search.fill(VIF);
    await page.getByLabel(`Select ${VIF}`).check();
    await expect(page.getByText('2 / ', { exact: false }).first()).toBeVisible();

    // Run.
    const run = page.getByTestId('fs-run');
    await expect(run).toHaveText(/^Run 2 methods$/);
    await expect(run).toBeEnabled();

    // Export is disabled until a run exists.
    await expect(page.getByTestId('fs-export-csv')).toBeDisabled();
    await run.click();

    // Results table: both methods present, status ok.
    const results = page.getByTestId('fs-results-table');
    const varRow = results.getByRole('row').filter({ hasText: VARIANCE });
    const vifRow = results.getByRole('row').filter({ hasText: VIF });
    await expect(varRow).toBeVisible({ timeout: 240_000 });
    await expect(vifRow).toBeVisible();
    await expect(varRow).toContainText(/ok/i);

    // variance_threshold drops the constant column.
    await varRow.getByRole('button', { name: 'Show' }).click();
    const dropped = page.locator('h5', { hasText: /^Dropped/ }).locator('xpath=following-sibling::p').first();
    await expect(dropped).toContainText('const');

    // Consensus table exists with a row per candidate column, including const.
    await expect(page.getByRole('heading', { name: 'Consensus', level: 2 })).toBeVisible();
    const consensus = page.getByTestId('fs-consensus-table');
    const consensusConst = consensus.getByRole('row').filter({ has: page.getByRole('cell', { name: 'const', exact: true }) });
    await expect(consensusConst).toBeVisible();
    await expect(consensus.getByRole('row').filter({ has: page.getByRole('cell', { name: 'x1', exact: true }) })).toBeVisible();

    // CSV export is enabled and produces a download.
    const csvButton = page.getByTestId('fs-export-csv');
    await expect(csvButton).toBeEnabled();
    const [download] = await Promise.all([page.waitForEvent('download'), csvButton.click()]);
    expect(download.suggestedFilename()).toMatch(/\.csv$/i);

    const artifactDir = path.join(process.cwd(), 'e2e', 'artifacts');
    mkdirSync(artifactDir, { recursive: true });
    await page.screenshot({ path: path.join(artifactDir, 'feature-selection-page.png'), fullPage: true });
  });
});
