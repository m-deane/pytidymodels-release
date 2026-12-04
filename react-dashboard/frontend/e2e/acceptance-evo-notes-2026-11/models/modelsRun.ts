import { readFileSync } from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { expect, type APIRequestContext, type Locator, type Page } from '@playwright/test';

/**
 * Shared set-up for the Model Details acceptance specs: upload real repo data
 * (`_md/__data/refinery_margins.csv`, rows filtered by country, values
 * untouched), run a workflow through the real backend, then open Model Details
 * on that job exactly as a returning user would (history entry in storage).
 */

const HERE = path.dirname(fileURLToPath(import.meta.url));
const REFINERY = path.resolve(HERE, '../../../../../_md/__data/refinery_margins.csv');

export const PREDICTORS = ['brent', 'dubai', 'wti', 'brent_cracking_nw_europe'];
export const FORMULA = `refinery_kbd ~ ${PREDICTORS.join(' + ')}`;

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

export interface RunOptions {
  countries: string[];
  fitMode: 'standard' | 'nested' | 'global';
  models?: Array<{ name: string; model_type: string; engine: string; params: Record<string, unknown> }>;
  walkForwardCv?: boolean;
  generateShap?: boolean;
}

const LINEAR = { name: 'Linear Regression', model_type: 'linear_reg', engine: 'sklearn', params: {} };

export async function runRefineryJob(request: APIRequestContext, opts: RunOptions): Promise<string> {
  const grouped = opts.fitMode !== 'standard';
  const upload = await request.post('/api/data/upload', {
    multipart: {
      file: {
        name: `refinery_${opts.countries.join('_').toLowerCase()}.csv`,
        mimeType: 'text/csv',
        buffer: refineryCsv(opts.countries, !grouped),
      },
    },
  });
  expect(upload.ok(), await upload.text()).toBeTruthy();
  const { file_id: fileId } = await upload.json();

  const roles: Record<string, unknown> = { target: 'refinery_kbd', date: 'date', predictors: PREDICTORS };
  if (grouped) roles.group = 'country';
  const run = await request.post('/api/workflow/run', {
    data: {
      data_file_id: fileId,
      column_roles: roles,
      split_config: { type: 'initial_time_split', prop: 0.8 },
      recipes: [{ name: 'base', formula: FORMULA, steps: [] }],
      models: opts.models ?? [LINEAR],
      workflow_set: { mode: 'cross', fit_mode: opts.fitMode, per_group_prep: true },
      tuning: { method: 'none' },
      // The payload the Train/Test Split panel sends with walk-forward on.
      cv: opts.walkForwardCv
        ? {
            type: 'time_series_cv',
            enabled: true,
            include_cv_metrics: false,
            initial: 60,
            assess: 12,
            skip: 12,
            slices: 4,
            cumulative: true,
          }
        : { type: 'vfold_cv', v: 2, enabled: false },
      metrics: { primary: 'rmse', all: ['rmse', 'mae', 'rsq'] },
      execution: { n_jobs: 1, generate_shap: opts.generateShap ?? false, random_seed: 1 },
    },
  });
  expect(run.ok(), await run.text()).toBeTruthy();
  const { job_id: jobId } = await run.json();

  let status = 'pending';
  for (let attempt = 0; attempt < 150; attempt += 1) {
    const poll = await request.get(`/api/workflow/status/${jobId}`);
    status = (await poll.json()).status;
    if (['completed', 'completed_with_errors', 'failed', 'cancelled'].includes(status)) break;
    await new Promise((r) => setTimeout(r, 2000));
  }
  expect(status === 'completed' || status === 'completed_with_errors', status).toBeTruthy();
  return jobId as string;
}

/** Open Model Details on `jobId` as the only run in history. */
export async function openModelDetails(page: Page, jobId: string): Promise<void> {
  await openModelTab(page, jobId, '/dashboard/details');
}

/**
 * Open the Explain tab (SHAP, Relationships and Story, which moved there from
 * Model Details) on `jobId` as the only run in history. It has the same
 * "Selected Model" picker, so `modelSelect` works on it.
 */
export async function openExplain(page: Page, jobId: string): Promise<void> {
  await openModelTab(page, jobId, '/dashboard/explain');
}

async function openModelTab(page: Page, jobId: string, urlPath: string): Promise<void> {
  await page.addInitScript((id) => {
    if (sessionStorage.getItem('__models_seeded')) return;
    sessionStorage.setItem('__models_seeded', '1');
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
              numWorkflows: 1,
              numModels: 1,
              recipes: ['base'],
              models: ['linear_reg'],
              tuningMethod: 'none',
            },
          ],
        },
        version: 0,
      }),
    );
    localStorage.removeItem('results-storage');
  }, jobId);
  await page.goto(urlPath);
  const skip = page.getByRole('button', { name: /skip tour/i });
  if (await skip.isVisible({ timeout: 2_000 }).catch(() => false)) await skip.click();
  await expect(page.getByText('Selected Model', { exact: true })).toBeVisible({ timeout: 60_000 });
}

/** The native <select> behind the "Selected Model" label. */
export function modelSelect(page: Page): Locator {
  return page
    .getByText('Selected Model', { exact: true })
    .locator('xpath=..')
    .locator('select');
}

/** The card whose header reads `title`. */
export function cardTitled(page: Page, title: string): Locator {
  return page
    .getByText(title, { exact: true })
    .first()
    .locator('xpath=ancestor::div[contains(@class,"shadow-[var(--shadow-md)]")][1]');
}
