/**
 * Retake the design-review frames after the dashboard fixes.
 *
 * Usage (frontend dev server on 5173, Playwright installed):
 *   node docs/reviews/capture_after.mjs
 *
 * The FastAPI backend is not required. CSV upload parses in the browser.
 * Comparison, details, and the time-series plot are hydrated from
 * react-dashboard/test_results.json. Dates and the test split are added
 * here; they are not in the source file. Forecast stays empty.
 */
import { createRequire } from 'node:module';
import { mkdir, readFile } from 'node:fs/promises';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const require = createRequire(new URL('../../react-dashboard/frontend/package.json', import.meta.url));
const { chromium } = require('playwright');

const here = path.dirname(fileURLToPath(import.meta.url));
const repoRoot = path.resolve(here, '../..');
const outDir = path.join(here, 'img/after');
const base = process.env.CAPTURE_BASE_URL || 'http://127.0.0.1:5173';
const csvPath = path.join(repoRoot, 'react-dashboard/frontend/e2e/fixtures/mini_ts.csv');

function withReviewFields(raw) {
  const byModel = new Map();
  for (const row of raw.outputs) {
    const key = row.model_id || row.model;
    if (!byModel.has(key)) byModel.set(key, []);
    byModel.get(key).push(row);
  }
  const outputs = [];
  for (const rows of byModel.values()) {
    const testFrom = Math.floor(rows.length * 0.8);
    rows.forEach((row, index) => {
      const month = new Date(Date.UTC(2016, index, 1));
      outputs.push({
        ...row,
        date: month.toISOString().slice(0, 10),
        split: index >= testFrom ? 'test' : 'train',
      });
    });
  }
  return { ...raw, outputs };
}

function historyState(jobId) {
  return {
    state: {
      workflowHistory: [
        {
          id: jobId,
          name: 'Design review fixture',
          timestamp: '2026-01-15T12:00:00.000Z',
          status: 'completed',
          duration: 4,
          numWorkflows: 2,
          numModels: 2,
          recipes: ['recipe_1'],
          models: ['linear_reg', 'rand_forest'],
          tuningMethod: 'none',
        },
      ],
    },
    version: 0,
  };
}

async function shot(page, name) {
  await page.screenshot({ path: path.join(outDir, name), animations: 'disabled' });
  console.log('wrote', name);
}

async function uploadCsv(page) {
  await page.goto(`${base}/workflow/data`, { waitUntil: 'networkidle' });
  await page.locator('[data-testid="data-upload-input"]').setInputFiles(csvPath);
  await page.getByText('y', { exact: true }).first().waitFor({ timeout: 15000 });
}

async function selectNav(page, navId) {
  const item = page.locator(`[data-nav-id="${navId}"]:visible`);
  if (await item.count()) {
    await item.first().click();
    return;
  }
  await page.getByRole('button', { name: 'Open navigation menu' }).click();
  const drawer = page.getByRole('dialog', { name: 'Navigation' });
  await drawer.waitFor();
  await drawer.locator(`[data-nav-id="${navId}"]`).click();
}

async function openGallery(page) {
  await selectNav(page, 'build');
  const add = page.getByRole('button', { name: /Open model gallery|Add Model/i }).first();
  await add.waitFor({ timeout: 10000 });
  await add.click();
  await page.getByText('Model Gallery').waitFor({ timeout: 10000 });
}

async function main() {
  const raw = JSON.parse(await readFile(path.join(repoRoot, 'react-dashboard/test_results.json'), 'utf8'));
  const results = withReviewFields(raw);
  const jobId = 'design-review-job';
  await mkdir(outDir, { recursive: true });

  const browser = await chromium.launch();
  const context = await browser.newContext();
  await context.addInitScript(() => {
    localStorage.setItem(
      'onboarding-storage',
      JSON.stringify({
        state: { hasSeenWizard: true, completedMilestones: [], dismissedTooltips: [] },
        version: 0,
      }),
    );
  });
  // Match the HTTP API only. A glob of **/api/** also swallows Vite modules
  // such as /src/api/export.ts and the page never mounts.
  const isHttpApi = (url) => new URL(url).pathname.startsWith('/api/');
  await context.route(isHttpApi, (route) =>
    route.fulfill({ status: 404, contentType: 'application/json', body: '{"detail":"backend down"}' })
  );
  await context.route(`**/api/results/${jobId}/outputs**`, (route) =>
    route.fulfill({ status: 200, contentType: 'application/json', body: JSON.stringify(results.outputs) })
  );
  await context.route(`**/api/results/${jobId}/coefficients**`, (route) =>
    route.fulfill({ status: 200, contentType: 'application/json', body: JSON.stringify(results.coefficients) })
  );
  await context.route(`**/api/results/${jobId}/stats**`, (route) =>
    route.fulfill({ status: 200, contentType: 'application/json', body: JSON.stringify(results.stats) })
  );
  await context.route(`**/api/data/samples/**`, (route) =>
    route.fulfill({ status: 500, contentType: 'application/json', body: '{"detail":"backend down"}' })
  );

  const page = await context.newPage();

  const frames = [
    ['1440x900', { width: 1440, height: 900 }],
    ['390x844', { width: 390, height: 844 }],
  ];

  for (const [label, viewport] of frames) {
    await page.setViewportSize(viewport);
    const wide = label.startsWith('1440');
    const tag = wide ? '1440' : '390';

    await page.goto(`${base}/workflow/data`, { waitUntil: 'networkidle' });
    await shot(page, `data-empty-${tag}.png`);
    if (wide) await page.screenshot({ path: path.join(outDir, 'data-empty-1440-full.png'), fullPage: true });

    if (!wide) {
      await page.getByRole('button', { name: 'Open navigation menu' }).click();
      await page.getByRole('dialog', { name: 'Navigation' }).waitFor();
      await shot(page, 'nav-drawer-390.png');
      await page.keyboard.press('Escape');
    }

    await uploadCsv(page);
    await shot(page, `data-loaded-${tag}.png`);
    if (wide) await page.screenshot({ path: path.join(outDir, 'data-loaded-1440-full.png'), fullPage: true });

    await selectNav(page, 'explore');
    await page.getByText(/Using the Data page roles/).waitFor({ timeout: 15000 });
    await shot(page, wide ? 'exploration-1440.png' : 'exploration-390.png');
    if (wide) await page.screenshot({ path: path.join(outDir, 'exploration-1440-full.png'), fullPage: true });

    await openGallery(page);
    await shot(page, `model-picker-${tag}.png`);
    if (wide) await page.screenshot({ path: path.join(outDir, 'model-picker-1440-full.png'), fullPage: true });
    const closeGallery = page.getByRole('button', { name: 'Close model gallery' });
    if (await closeGallery.count()) await closeGallery.click();

    const recipeSection = page.locator('#section-recipe');
    if (await recipeSection.count()) {
      const hatch = recipeSection.getByRole('button', { name: /customise/i }).first();
      if (await hatch.isVisible().catch(() => false) && (await hatch.getAttribute('aria-expanded')) !== 'true') {
        await hatch.click();
      }
    }

    const recipe = page.getByTestId('recipe-studio');
    if (await recipe.count()) {
      await recipe.scrollIntoViewIfNeeded();
      await shot(page, `recipe-builder-${tag}.png`);
      if (wide) await page.screenshot({ path: path.join(outDir, 'recipe-builder-1440-full.png'), fullPage: true });
    }
    const tuning = page.getByTestId('tuning-headline');
    if (wide && (await tuning.count())) {
      await tuning.scrollIntoViewIfNeeded();
      await shot(page, 'build-tuning-1440.png');
    }
    const execute = page.getByTestId('execute-headline');
    if (await execute.count()) {
      await execute.scrollIntoViewIfNeeded();
      await shot(page, wide ? 'build-execute-1440.png' : 'build-390.png');
    }
    await page.evaluate(() => window.scrollTo(0, 0));
    await shot(page, wide ? 'build-overview-1440.png' : 'build-390.png');
    if (wide) await page.screenshot({ path: path.join(outDir, 'build-overview-1440-full.png'), fullPage: true });

    if (wide) {
      await selectNav(page, 'data');
      await page.getByText('Drop files here or click to upload').waitFor({ timeout: 10000 });
      // The example list lives in a closed <details>. A layout click misses
      // it; open the element and invoke the button directly.
      await page.evaluate(() => {
        const button = [...document.querySelectorAll('button')].find((el) =>
          el.textContent?.includes('air_passengers.csv'),
        );
        const library = button?.closest('details');
        if (library) library.open = true;
        button?.click();
      });
      await page.getByRole('button', { name: 'Upload a CSV', exact: true }).waitFor({ timeout: 10000 });
      await page.evaluate(() => {
        const library = [...document.querySelectorAll('details')].find((el) =>
          el.querySelector('summary')?.textContent?.includes('Dataset library'),
        );
        if (library) library.open = true;
      });
      await shot(page, 'data-sample-error-1440.png');
      await page.setInputFiles('[data-testid="data-upload-input"]', {
        name: 'notes.txt',
        mimeType: 'text/plain',
        buffer: Buffer.from('not a csv'),
      });
      await page.getByText(/not a CSV or Parquet/i).waitFor({ timeout: 10000 });
      await shot(page, 'data-badfile-error-1440.png');
    }
  }

  // Empty dashboard (no hydrated history).
  await page.setViewportSize({ width: 1440, height: 900 });
  for (const [route, name] of [
    ['/dashboard/comparison', 'compare-empty-1440.png'],
    ['/dashboard/details', 'details-empty-1440.png'],
    ['/dashboard/leaderboard', 'leaderboard-empty-1440.png'],
    ['/dashboard/tuning', 'tuning-empty-1440.png'],
    ['/dashboard/forecast', 'forecast-empty-1440.png'],
    ['/dashboard/whatif', 'whatif-empty-1440.png'],
    ['/dashboard/reconcile', 'reconcile-empty-1440.png'],
    ['/dashboard/reports', 'reports-empty-1440.png'],
  ]) {
    await page.goto(`${base}${route}`, { waitUntil: 'networkidle' });
    await shot(page, name);
  }
  await page.setViewportSize({ width: 390, height: 844 });
  for (const [route, name] of [
    ['/dashboard/comparison', 'compare-empty-390.png'],
    ['/dashboard/forecast', 'forecast-390.png'],
    ['/dashboard/tuning', 'tuning-390.png'],
  ]) {
    await page.goto(`${base}${route}`, { waitUntil: 'networkidle' });
    await shot(page, name);
  }

  // Hydrated results. A fresh context so the results store has not already hydrated.
  const hydrated = await browser.newContext();
  await hydrated.addInitScript((payload) => {
    localStorage.setItem('workflow-storage', JSON.stringify(payload));
    localStorage.setItem(
      'onboarding-storage',
      JSON.stringify({
        state: { hasSeenWizard: true, completedMilestones: [], dismissedTooltips: [] },
        version: 0,
      }),
    );
  }, historyState(jobId));
  await hydrated.route(isHttpApi, (route) =>
    route.fulfill({ status: 404, contentType: 'application/json', body: '{}' })
  );
  await hydrated.route(`**/api/results/${jobId}/outputs**`, async (route) => {
    // The comparison tab is lazy. Hold the response until that chunk has
    // mounted, so the section skeleton is on screen long enough to shoot.
    await new Promise((resolve) => setTimeout(resolve, 5000));
    await route.fulfill({ status: 200, contentType: 'application/json', body: JSON.stringify(results.outputs) });
  });
  await hydrated.route(`**/api/results/${jobId}/coefficients**`, (route) =>
    route.fulfill({ status: 200, contentType: 'application/json', body: JSON.stringify(results.coefficients) })
  );
  await hydrated.route(`**/api/results/${jobId}/stats**`, (route) =>
    route.fulfill({ status: 200, contentType: 'application/json', body: JSON.stringify(results.stats) })
  );
  const slow = await hydrated.newPage();
  await slow.setViewportSize({ width: 1440, height: 900 });
  await slow.goto(`${base}/dashboard/comparison`, { waitUntil: 'domcontentloaded' });
  await slow.getByRole('status', { name: 'Loading previous results' }).waitFor({ timeout: 15000 });
  await shot(slow, 'compare-loading-1440.png');
  await slow.getByText('Model Comparison (Time Series)').waitFor({ timeout: 20000 });
  await shot(slow, 'compare-1440.png');
  await slow.screenshot({ path: path.join(outDir, 'compare-1440-full.png'), fullPage: true });
  await slow.getByText('Model Comparison (Time Series)').scrollIntoViewIfNeeded();
  await slow.waitForTimeout(1500);
  await shot(slow, 'compare-plot-1440.png');

  await slow.evaluate(() => localStorage.setItem('theme-storage', JSON.stringify({ state: { theme: 'light' }, version: 0 })));
  await slow.reload({ waitUntil: 'networkidle' });
  await shot(slow, 'compare-light-1440.png');
  await slow.close();

  const phone = await hydrated.newPage();
  await phone.setViewportSize({ width: 390, height: 844 });
  await phone.goto(`${base}/dashboard/comparison`, { waitUntil: 'networkidle' });
  await phone.getByText('Model Comparison (Time Series)').waitFor({ timeout: 20000 });
  await shot(phone, 'compare-390.png');
  await phone.screenshot({ path: path.join(outDir, 'compare-390-full.png'), fullPage: true });

  await phone.setViewportSize({ width: 1440, height: 900 });
  for (const [route, name] of [
    ['/dashboard/details', 'details-1440.png'],
    ['/dashboard/leaderboard', 'leaderboard-1440.png'],
    ['/dashboard/tuning', 'tuning-1440.png'],
    ['/dashboard/forecast', 'forecast-1440.png'],
    ['/dashboard/whatif', 'whatif-1440.png'],
    ['/dashboard/reconcile', 'reconcile-1440.png'],
    ['/dashboard/reports', 'reports-1440.png'],
  ]) {
    await phone.goto(`${base}${route}`, { waitUntil: 'networkidle' });
    await shot(phone, name);
    if (name.startsWith('forecast') || name.startsWith('details') || name.startsWith('tuning')) {
      await phone.screenshot({ path: path.join(outDir, name.replace('.png', '-full.png')), fullPage: true });
    }
  }
  await phone.setViewportSize({ width: 390, height: 844 });
  await phone.goto(`${base}/dashboard/details`, { waitUntil: 'networkidle' });
  await shot(phone, 'details-390.png');

  await browser.close();
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
