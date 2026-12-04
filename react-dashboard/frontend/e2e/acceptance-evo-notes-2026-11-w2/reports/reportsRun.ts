import { readFileSync } from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { expect, type APIRequestContext, type Locator, type Page } from '@playwright/test';

/**
 * Shared set-up for the Reports-tab acceptance specs.
 *
 * Real repo data (`_md/__data/refinery_margins.csv`, rows filtered by country,
 * values untouched) goes through the real backend (`/api/workflow/run`), and
 * the Reports tab opens on the finished job the way a returning user sees it:
 * one history entry in storage.
 *
 * Two runs of linear_reg + decision_tree:
 *  - nested: one model per country (Algeria, Denmark, Italy);
 *  - single: one ungrouped series (Algeria, no country column).
 */

const HERE = path.dirname(fileURLToPath(import.meta.url));
const REFINERY = path.resolve(HERE, '../../../../../_md/__data/refinery_margins.csv');

export const PREDICTORS = ['brent', 'dubai', 'wti', 'brent_cracking_nw_europe'];
export const FORMULA = `refinery_kbd ~ ${PREDICTORS.join(' + ')}`;
export const NESTED_COUNTRIES = ['Algeria', 'Denmark', 'Italy'];
export const MODEL_TYPES = ['linear_reg', 'decision_tree'];

const MODELS = [
  { name: 'Linear Regression', model_type: 'linear_reg', engine: 'sklearn', params: {} },
  { name: 'Decision Tree', model_type: 'decision_tree', engine: 'sklearn', params: { tree_depth: 3 } },
];

/** Rows of refinery_margins.csv for the given countries. */
export function refineryCsv(countries: string[], dropCountry: boolean): Buffer {
  const lines = readFileSync(REFINERY, 'utf8').trim().split(/\r?\n/);
  const header = lines[0].split(',');
  const countryIdx = header.indexOf('country');
  const keep = lines.slice(1).filter((line) => countries.includes(line.split(',')[countryIdx]));
  const strip = (cells: string[]) => (dropCountry ? cells.filter((_, i) => i !== countryIdx) : cells);
  const out = [strip(header).join(','), ...keep.map((l) => strip(l.split(',')).join(','))];
  return Buffer.from(`${out.join('\n')}\n`, 'utf8');
}

export type RunKind = 'nested' | 'single';

/** Upload the data, run the workflow and wait for it to finish. Returns the job id. */
export async function runReportsJob(request: APIRequestContext, kind: RunKind): Promise<string> {
  const grouped = kind === 'nested';
  const countries = grouped ? NESTED_COUNTRIES : ['Algeria'];
  const upload = await request.post('/api/data/upload', {
    multipart: {
      file: {
        name: `refinery_reports_${kind}.csv`,
        mimeType: 'text/csv',
        buffer: refineryCsv(countries, !grouped),
      },
    },
  });
  expect(upload.ok(), await upload.text()).toBeTruthy();
  const { file_id: fileId } = await upload.json();

  const roles: Record<string, unknown> = { target: 'refinery_kbd', date: 'date', predictors: PREDICTORS };
  if (grouped) roles.group = 'country';
  const start = () =>
    request.post('/api/workflow/run', {
      data: {
        data_file_id: fileId,
        column_roles: roles,
        split_config: { type: 'initial_time_split', prop: 0.8 },
        recipes: [{ name: 'base', formula: FORMULA, steps: [] }],
        models: MODELS,
        workflow_set: { mode: 'cross', fit_mode: grouped ? 'nested' : 'standard', per_group_prep: true },
        tuning: { method: 'none' },
        cv: { type: 'vfold_cv', v: 2, enabled: false },
        metrics: { primary: 'rmse', all: ['rmse', 'mae', 'rsq'] },
        execution: { n_jobs: 1, generate_shap: false, random_seed: 1 },
      },
    });
  // The run route allows 10 starts a minute; wait out a window if other specs
  // have just used it.
  let run = await start();
  for (let attempt = 0; run.status() === 429 && attempt < 5; attempt += 1) {
    await new Promise((r) => setTimeout(r, 15_000));
    run = await start();
  }
  expect(run.ok(), await run.text()).toBeTruthy();
  const { job_id: jobId } = await run.json();

  let status = 'pending';
  for (let attempt = 0; attempt < 150; attempt += 1) {
    status = (await (await request.get(`/api/workflow/status/${jobId}`)).json()).status;
    if (['completed', 'completed_with_errors', 'failed', 'cancelled'].includes(status)) break;
    await new Promise((r) => setTimeout(r, 2000));
  }
  expect(status === 'completed' || status === 'completed_with_errors', status).toBeTruthy();
  return jobId as string;
}

/** Number of coefficient rows the backend stored for the job. */
export async function coefficientRowCount(request: APIRequestContext, jobId: string): Promise<number> {
  const response = await request.get(`/api/results/${jobId}/coefficients`);
  expect(response.ok(), await response.text()).toBeTruthy();
  const rows = await response.json();
  expect(Array.isArray(rows)).toBeTruthy();
  return rows.length as number;
}

/**
 * Holdout RMSE of every (country, model) pair of a job, as the backend stored
 * it, cut to one decimal so it can be found in a table whatever its rounding
 * (150.7705 -> "150.7").
 */
export async function testRmseByGroup(
  request: APIRequestContext,
  jobId: string,
): Promise<Record<string, string[]>> {
  const response = await request.get(`/api/results/${jobId}/stats`);
  expect(response.ok(), await response.text()).toBeTruthy();
  const rows = (await response.json()) as Array<Record<string, unknown>>;
  const out: Record<string, string[]> = {};
  for (const row of rows) {
    if (row.metric !== 'rmse' || row.split !== 'test' || typeof row.value !== 'number') continue;
    const group = String(row.group ?? '');
    (out[group] ??= []).push((Math.floor(row.value * 10) / 10).toFixed(1));
  }
  return out;
}

/** Open the Reports tab on `jobId` as the only run in history, with an empty report. */
export async function openReports(page: Page, jobId: string): Promise<void> {
  await page.addInitScript((id) => {
    if (sessionStorage.getItem('__reports_seeded')) return;
    sessionStorage.setItem('__reports_seeded', '1');
    localStorage.setItem(
      'onboarding-storage',
      JSON.stringify({ state: { hasSeenWizard: true, showWizard: false }, version: 0 }),
    );
    localStorage.setItem(
      'workflow-storage',
      JSON.stringify({
        state: {
          workflowHistory: [
            {
              id,
              name: 'Refinery margins',
              timestamp: new Date().toISOString(),
              status: 'completed',
              duration: 1,
              numWorkflows: 2,
              numModels: 2,
              recipes: ['base'],
              models: ['linear_reg', 'decision_tree'],
              tuningMethod: 'none',
            },
          ],
        },
        version: 0,
      }),
    );
    localStorage.removeItem('results-storage');
    localStorage.removeItem('report-tile-storage');
  }, jobId);
  await page.goto('/dashboard/reports');
  const skip = page.getByRole('button', { name: /skip tour/i });
  if (await skip.isVisible({ timeout: 2_000 }).catch(() => false)) await skip.click();
  await expect(page.getByText('Choose a Template', { exact: true })).toBeVisible({ timeout: 60_000 });
  // The job is restored from the backend after the tab mounts.
  await expect(page.getByRole('button', { name: /export report/i })).toBeEnabled({ timeout: 60_000 });
}

/** Pick a template card in the gallery by its label. */
export async function applyTemplate(page: Page, label: string): Promise<void> {
  const gallery = page.getByText('Choose a Template', { exact: true }).locator('xpath=..');
  await gallery.getByRole('button', { name: new RegExp(`^${label}`) }).click();
  await expect(page.locator('.ipad-tile-grid')).toBeVisible({ timeout: 15_000 });
}

/** The report tile whose header reads `title`. */
export function tile(page: Page, title: string): Locator {
  return page
    .locator('.ipad-tile-grid > div')
    .filter({ has: page.getByText(title, { exact: true }) })
    .first();
}

/** The report-level group selector in the Reports header. */
export function groupSelector(page: Page): Locator {
  return page.getByLabel('Filter report by group');
}

export interface PlotTrace {
  type: string;
  name: string;
  x: string[];
  y: string[];
}

/** The traces Plotly drew in a tile (empty when the tile holds no Plotly chart). */
export async function plotTraces(tileLocator: Locator): Promise<PlotTrace[]> {
  return tileLocator.evaluate((el) => {
    const gd = el.querySelector('.js-plotly-plot') as (HTMLElement & { data?: unknown[] }) | null;
    if (!gd || !Array.isArray(gd.data)) return [];
    return (gd.data as Array<Record<string, unknown>>).map((t) => ({
      type: String(t.type ?? 'scatter'),
      name: String(t.name ?? ''),
      x: Array.isArray(t.x) ? (t.x as unknown[]).map(String) : [],
      y: Array.isArray(t.y) ? (t.y as unknown[]).map(String) : [],
    }));
  });
}

export interface ChartBox {
  /** Plotly charts inside the tile. */
  plotly: number;
  /** Height of the first Plotly chart, in CSS pixels (0 when there is none). */
  plotHeight: number;
  /** Hand-drawn SVG pictures in the tile body (icons excluded). */
  staticSvg: number;
}

/** How a chart tile is drawn: by Plotly (and how tall), or as a static SVG picture. */
export async function chartBox(tileLocator: Locator): Promise<ChartBox> {
  return tileLocator.evaluate((el) => {
    const plots = [...el.querySelectorAll('.js-plotly-plot')];
    const staticSvg = [...el.querySelectorAll('svg[viewBox]')].filter(
      (svg) => !svg.closest('.js-plotly-plot') && !svg.classList.contains('lucide'),
    ).length;
    return {
      plotly: plots.length,
      plotHeight: plots.length ? Math.round(plots[0].getBoundingClientRect().height) : 0,
      staticSvg,
    };
  });
}
