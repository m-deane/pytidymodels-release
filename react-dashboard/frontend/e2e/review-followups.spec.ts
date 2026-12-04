import { expect, test, type Locator, type Page } from '@playwright/test';
import {
  FOREST,
  FORMULA,
  LINEAR,
  PREDICTORS,
  openDashboard,
  refineryCsv,
  runJob,
  uploadCsv,
} from './acceptance-evo-notes-2026-11/compare/compareRun';

/**
 * Follow-ups from the December review, checked in the browser against one
 * real run: Algeria's rows of `_md/__data/refinery_margins.csv`, a linear
 * model and a random forest, fitted by the real backend.
 *
 *  (a) East of UTC, a model's outputs start and end on the stored days.
 *  (b) MDA is a percentage in the comparison table, equal to the stored
 *      fraction times 100.
 *  (c) The Durbin-Watson cell of the model nearer 2 is coloured the better one.
 *  (d) A run reopened from Experiments has every output row.
 *
 * Model Details has no MDA figure (its cards are RMSE, MAE, SMAPE and R²), so
 * (b) reads the comparison table only.
 */

const LINEAR_ID = 'formula_1_linear_reg';
const FOREST_ID = 'formula_1_rand_forest';
const MODEL_IDS = [LINEAR_ID, FOREST_ID];

interface OutputRecord {
  date: string;
  model_id: string;
  split: string;
}

interface StatRecord {
  split: string;
  metric: string;
  value: number;
  model: string | null;
  model_id: string;
}

let jobId = '';
/** `YYYY-MM-DD` of every row of the uploaded file, in file order. */
let csvDays: string[] = [];
let outputs: OutputRecord[] = [];
let outputsTotal = 0;
let stats: StatRecord[] = [];

/** The off-screen text summary of the forecast chart inside `scope`. */
function forecastSummary(scope: Page | Locator): Locator {
  return scope.locator('figure p.sr-only').filter({ hasText: /^Forecast vs actual for / }).first();
}

/** Parts of "Forecast vs actual for 1 fitted series over 192 points from A to B, ...". */
function readSummary(text: string): { series: number; points: number; from: string; to: string } {
  const match = /for (\d+) fitted series over (\d+) points from (\d{4}-\d{2}-\d{2}) to (\d{4}-\d{2}-\d{2})/.exec(text);
  expect(match, `chart summary: ${text}`).not.toBeNull();
  return { series: Number(match![1]), points: Number(match![2]), from: match![3], to: match![4] };
}

function comparisonTable(page: Page): Locator {
  return page.getByRole('grid', { name: 'Model comparison results' });
}

/** The comparison-table cell of `modelId` under the column whose full label is `label`. */
async function tableCell(page: Page, modelId: string, label: string): Promise<Locator> {
  const table = comparisonTable(page);
  const headers = table.locator('thead th');
  const titles = await headers.evaluateAll((cells) => cells.map((th) => th.getAttribute('title') ?? ''));
  const index = titles.indexOf(`Sort by ${label}`);
  expect(index, `column "${label}" in ${JSON.stringify(titles)}`).toBeGreaterThanOrEqual(0);
  const row = table.locator('tbody tr').filter({ has: page.locator(`span[title="${modelId}"]`) });
  await expect(row).toHaveCount(1);
  return row.locator('td').nth(index);
}

test.beforeAll(async ({ request }) => {
  test.setTimeout(400_000);
  const csv = refineryCsv(['Algeria'], true);
  const lines = csv.toString('utf8').trim().split('\n');
  const dateIdx = lines[0].split(',').indexOf('date');
  csvDays = lines.slice(1).map((line) => line.split(',')[dateIdx].slice(0, 10));

  const fileId = await uploadCsv(request, 'refinery_algeria_followups.csv', csv);
  jobId = await runJob(request, {
    fileId,
    roles: { target: 'refinery_kbd', date: 'date', predictors: PREDICTORS },
    formula: FORMULA,
    fitMode: 'standard',
    models: [LINEAR, FOREST],
  });

  const page = await request.get(`/api/results/${jobId}/outputs?limit=500000&offset=0`);
  expect(page.ok(), await page.text()).toBeTruthy();
  const body = (await page.json()) as { data: OutputRecord[]; total: number };
  outputs = body.data;
  outputsTotal = body.total;
  expect(outputsTotal).toBeGreaterThan(0);
  expect(outputs).toHaveLength(outputsTotal);

  const statsResponse = await request.get(`/api/results/${jobId}/stats`);
  expect(statsResponse.ok(), await statsResponse.text()).toBeTruthy();
  const statsBody = await statsResponse.json();
  stats = (Array.isArray(statsBody) ? statsBody : statsBody.data) as StatRecord[];
});

test.describe('east of UTC', () => {
  test.use({ timezoneId: 'Asia/Tokyo' });

  test('a model\'s outputs start and end on the stored days', async ({ page }) => {
    test.setTimeout(300_000);
    expect(await page.evaluate(() => new Date(2006, 0, 1).getTimezoneOffset())).toBe(-540);

    const firstDay = [...csvDays].sort()[0];
    const lastDay = [...csvDays].sort()[csvDays.length - 1];
    const storedDays = outputs.filter((o) => o.model_id === LINEAR_ID).map((o) => o.date.slice(0, 10)).sort();
    // The run kept the file's dates: the model has a row for the first and the last one.
    expect(storedDays[0]).toBe(firstDay);
    expect(storedDays[storedDays.length - 1]).toBe(lastDay);

    await openDashboard(page, jobId, '/dashboard/details');
    const details = forecastSummary(page);
    await expect(details).toHaveText(/from \d{4}-\d{2}-\d{2} to \d{4}-\d{2}-\d{2}/, { timeout: 120_000 });
    const shown = readSummary(await details.innerText());
    expect(shown.from).toBe(firstDay);
    expect(shown.to).toBe(lastDay);
    expect(shown.points).toBe(storedDays.length);

    // The drawn x values are the same days: the first and last points of the actuals trace.
    const drawn = await page.evaluate(() => {
      const plot = document.querySelector('figure .js-plotly-plot') as (HTMLElement & { data?: Array<{ x?: unknown[] }> }) | null;
      const xs = (plot?.data ?? []).flatMap((trace) => (trace.x ?? []).map(String)).filter((x) => /^\d{4}-\d{2}-\d{2}/.test(x));
      const days = xs.map((x) => x.slice(0, 10)).sort();
      return { first: days[0], last: days[days.length - 1] };
    });
    expect(drawn).toEqual({ first: firstDay, last: lastDay });

    await page.goto('/dashboard/comparison');
    await expect(page.getByText('Summary Statistics', { exact: true })).toBeVisible({ timeout: 120_000 });
    const comparison = readSummary(await forecastSummary(page).innerText());
    expect(comparison.from).toBe(firstDay);
    expect(comparison.to).toBe(lastDay);
  });
});

test('MDA is a percentage in the comparison table, the stored fraction times 100', async ({ page }) => {
  test.setTimeout(300_000);
  await openDashboard(page, jobId, '/dashboard/comparison');
  await expect(page.getByText('Summary Statistics', { exact: true })).toBeVisible({ timeout: 120_000 });

  for (const modelId of MODEL_IDS) {
    const stored = stats.find((s) => s.model_id === modelId && s.split === 'test' && s.metric === 'mda');
    expect(stored, `stored test MDA of ${modelId}`).toBeTruthy();
    // The holdout row is a fraction.
    expect(stored!.value).toBeGreaterThanOrEqual(0);
    expect(stored!.value).toBeLessThanOrEqual(1);

    const cell = await tableCell(page, modelId, 'Test MDA');
    const text = (await cell.innerText()).trim();
    expect(text).toMatch(/^\d{1,3}\.\d%$/);
    expect(text).toBe(`${(stored!.value * 100).toFixed(1)}%`);
  }
});

test('the Durbin-Watson cell of the model nearer 2 has the better colour', async ({ page }) => {
  test.setTimeout(300_000);
  await openDashboard(page, jobId, '/dashboard/comparison');
  await expect(page.getByText('Summary Statistics', { exact: true })).toBeVisible({ timeout: 120_000 });

  const read = async (modelId: string) => {
    const cell = await tableCell(page, modelId, 'Durbin-Watson');
    const value = Number((await cell.innerText()).trim());
    expect(Number.isFinite(value), `D-W of ${modelId}`).toBe(true);
    // The cell's wash runs from green (best) to red (worst).
    const colour = await cell.evaluate((td) => getComputedStyle(td).backgroundColor);
    const [red, green] = (colour.match(/[\d.]+/g) ?? []).map(Number);
    return { modelId, distance: Math.abs(value - 2), greenness: green - red, colour };
  };
  const cells = [await read(LINEAR_ID), await read(FOREST_ID)];
  expect(cells[0].distance, 'the two models differ in Durbin-Watson').not.toBe(cells[1].distance);
  const [nearer, farther] = [...cells].sort((a, b) => a.distance - b.distance);
  expect(nearer.greenness, `${JSON.stringify(nearer)} vs ${JSON.stringify(farther)}`).toBeGreaterThan(farther.greenness);
});

test('a run reopened from Experiments has every output row', async ({ page }) => {
  test.setTimeout(400_000);
  // No history entry: the dashboard starts with no run loaded.
  await page.addInitScript(() => {
    if (sessionStorage.getItem('__followups_seeded')) return;
    sessionStorage.setItem('__followups_seeded', '1');
    localStorage.setItem(
      'onboarding-storage',
      JSON.stringify({ state: { hasSeenWizard: true, showWizard: false }, version: 0 }),
    );
    localStorage.setItem('workflow-storage', JSON.stringify({ state: { workflowHistory: [] }, version: 0 }));
    localStorage.removeItem('results-storage');
  });

  await page.goto('/dashboard/experiments');
  const skip = page.getByRole('button', { name: /skip tour/i });
  if (await skip.isVisible({ timeout: 2_000 }).catch(() => false)) await skip.click();
  const row = page.locator(`[data-testid="experiments-row"][data-job-id="${jobId}"]`);
  await expect(row).toBeVisible({ timeout: 180_000 });
  await row.getByRole('button', { name: /^Reopen run of/ }).click();
  await expect(page.getByText('Summary Statistics', { exact: true })).toBeVisible({ timeout: 120_000 });

  // The comparison chart draws every model: its summary counts every output row.
  const total = (await (await page.request.get(`/api/results/${jobId}/outputs?limit=1&offset=0`)).json()).total as number;
  expect(total).toBe(outputsTotal);
  const comparison = readSummary(await forecastSummary(page).innerText());
  expect(comparison.series).toBe(MODEL_IDS.length);
  expect(comparison.points).toBe(total);

  // Model by model, Model Details draws that model's rows; together they are the total.
  await page.goto('/dashboard/details');
  const picker = page.getByText('Selected Model', { exact: true }).locator('xpath=..').locator('select');
  await expect(picker).toBeVisible({ timeout: 120_000 });
  let drawn = 0;
  for (const modelId of MODEL_IDS) {
    const option = await picker.locator('option').evaluateAll(
      (options, id) => (options as HTMLOptionElement[]).find((o) => o.value.includes(id) || (o.textContent ?? '').includes(id))?.value ?? null,
      modelId,
    );
    expect(option, `picker option for ${modelId}`).not.toBeNull();
    await picker.selectOption(option!);
    const expected = outputs.filter((o) => o.model_id === modelId).length;
    await expect(forecastSummary(page)).toHaveText(new RegExp(`over ${expected} points`), { timeout: 60_000 });
    drawn += readSummary(await forecastSummary(page).innerText()).points;
  }
  expect(drawn).toBe(total);
});
