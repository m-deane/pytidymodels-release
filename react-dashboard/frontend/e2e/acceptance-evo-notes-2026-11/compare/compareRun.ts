import { execFileSync } from 'node:child_process';
import { readFileSync } from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { expect, type APIRequestContext, type Locator, type Page } from '@playwright/test';

/**
 * Shared set-up for the Compare-tab acceptance specs.
 *
 * - Real repo data: `_md/__data/refinery_margins.csv`, rows filtered by
 *   country, values untouched.
 * - As-of data: the GDIST generator (`_md/__data/generate_gdist_fvm_synthetic.py`)
 *   turned into a vintage table the same way the backend's as-of signal
 *   service does (monthly means, `create_vintage_data`, one-month publication
 *   lag). The generator runs through the venv `python` (override: E2E_PYTHON).
 *
 * Jobs run through the real backend (`/api/workflow/run`) and the dashboard
 * opens them as a returning user would: a history entry in storage.
 */

const HERE = path.dirname(fileURLToPath(import.meta.url));
const REPO = path.resolve(HERE, '../../../../..');
const REFINERY = path.join(REPO, '_md/__data/refinery_margins.csv');
const GDIST_GENERATOR = path.join(REPO, '_md/__data/generate_gdist_fvm_synthetic.py');

export const PREDICTORS = ['brent', 'dubai', 'wti', 'brent_cracking_nw_europe'];
export const FORMULA = `refinery_kbd ~ ${PREDICTORS.join(' + ')}`;
export const COUNTRIES = ['Algeria', 'Denmark'];

export const GDIST_TARGET = 'target_gasoil_spread_m2m3';
export const GDIST_FEATURES = [
  'brent',
  'diesel_crack',
  'crude_inventory_days',
  'refinery_utilization',
  'demand_index',
];
export const GDIST_AS_OF = { vintageColumn: 'as_of_date', asOfDate: '2023-12-31', selection: 'latest' as const };

export const LINEAR = { name: 'Linear Regression', model_type: 'linear_reg', engine: 'sklearn', params: {} };
export const FOREST = {
  name: 'Random Forest',
  model_type: 'rand_forest',
  engine: 'sklearn',
  params: { trees: 50 },
};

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

const GDIST_VINTAGE_SCRIPT = `
import importlib.util, sys
import pandas as pd
spec = importlib.util.spec_from_file_location("gdist_gen", sys.argv[1])
gen = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gen)
from py_backtest.vintage_utils import create_vintage_data
feats = sys.argv[3].split(",")
target = sys.argv[4]
daily = gen.generate_synthetic_data(n_samples=1461, random_seed=42, n_groups=2, start_date="2020-01-01")
d = daily[daily["group"] == sys.argv[2]].copy()
d["date"] = d["date"].dt.to_period("M").dt.to_timestamp()
monthly = d.groupby("date")[feats + [target]].mean().reset_index()
table = create_vintage_data(monthly, date_column="date", n_revisions=2, revision_std=0.02,
                            revision_lag="1 month", seed=42)
table["as_of_date"] = table["as_of_date"] + pd.DateOffset(months=1)
sys.stdout.write(table.sort_values(["date", "as_of_date"]).to_csv(index=False))
`;

/** GDIST generator output for one plant as a vintage (as-of) table, as CSV. */
export function gdistAsOfCsv(group = 'GOE_NW'): Buffer {
  const python = process.env.E2E_PYTHON || 'python';
  const csv = execFileSync(
    python,
    ['-c', GDIST_VINTAGE_SCRIPT, GDIST_GENERATOR, group, GDIST_FEATURES.join(','), GDIST_TARGET],
    { cwd: REPO, maxBuffer: 32 * 1024 * 1024 },
  );
  return Buffer.from(csv);
}

export async function uploadCsv(request: APIRequestContext, name: string, buffer: Buffer): Promise<string> {
  const upload = await request.post('/api/data/upload', {
    multipart: { file: { name, mimeType: 'text/csv', buffer } },
  });
  expect(upload.ok(), await upload.text()).toBeTruthy();
  return (await upload.json()).file_id as string;
}

export interface JobSpec {
  fileId: string;
  roles: Record<string, unknown>;
  formula: string;
  fitMode: 'standard' | 'nested' | 'global';
  models: Array<{ name: string; model_type: string; engine: string; params: Record<string, unknown> }>;
  asOf?: { vintage_column: string; as_of_date: string; selection: 'latest' | 'exact' };
  /** Ask the run to compute SHAP values (default false). */
  generateShap?: boolean;
}

export async function runJob(request: APIRequestContext, spec: JobSpec): Promise<string> {
  const run = await request.post('/api/workflow/run', {
    data: {
      data_file_id: spec.fileId,
      column_roles: spec.roles,
      split_config: { type: 'initial_time_split', prop: 0.8 },
      recipes: [{ name: 'base', formula: spec.formula, steps: [] }],
      models: spec.models,
      workflow_set: { mode: 'cross', fit_mode: spec.fitMode, per_group_prep: true },
      tuning: { method: 'none' },
      cv: { type: 'vfold_cv', v: 2, enabled: false },
      metrics: { primary: 'rmse', all: ['rmse', 'mae', 'rsq'] },
      execution: { n_jobs: 1, generate_shap: spec.generateShap ?? false, random_seed: 1 },
      ...(spec.asOf ? { as_of: spec.asOf } : {}),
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

/** Nested (per-country) refinery job with a linear and a forest model. */
export async function runNestedRefinery(request: APIRequestContext): Promise<string> {
  const fileId = await uploadCsv(request, 'refinery_algeria_denmark.csv', refineryCsv(COUNTRIES, false));
  return runJob(request, {
    fileId,
    roles: { target: 'refinery_kbd', date: 'date', predictors: PREDICTORS, group: 'country' },
    formula: FORMULA,
    fitMode: 'nested',
    models: [LINEAR, FOREST],
  });
}

/** Standard (single-series) refinery job with a linear and a forest model. */
export async function runStandardRefinery(request: APIRequestContext): Promise<string> {
  const fileId = await uploadCsv(request, 'refinery_algeria.csv', refineryCsv(['Algeria'], true));
  return runJob(request, {
    fileId,
    roles: { target: 'refinery_kbd', date: 'date', predictors: PREDICTORS },
    formula: FORMULA,
    fitMode: 'standard',
    models: [LINEAR, FOREST],
  });
}

export interface OpenOptions {
  /** Persisted Data-tab state (upload id, as-of snapshot, date column). */
  dataConfig?: Record<string, unknown>;
}

/** Open `path` with `jobId` as the only run in history. */
export async function openDashboard(page: Page, jobId: string, urlPath: string, opts: OpenOptions = {}) {
  await page.addInitScript(
    ({ id, dataConfig }) => {
      if (sessionStorage.getItem('__compare_seeded')) return;
      sessionStorage.setItem('__compare_seeded', '1');
      localStorage.setItem(
        'onboarding-storage',
        JSON.stringify({ state: { hasSeenWizard: true, showWizard: false }, version: 0 }),
      );
      localStorage.setItem(
        'workflow-storage',
        JSON.stringify({
          state: {
            ...(dataConfig ? { dataConfig } : {}),
            workflowHistory: [
              {
                id,
                name: 'Compare acceptance run',
                timestamp: new Date().toISOString(),
                status: 'completed',
                duration: 1,
                numWorkflows: 2,
                numModels: 2,
                recipes: ['base'],
                models: ['linear_reg', 'rand_forest'],
                tuningMethod: 'none',
              },
            ],
          },
          version: 0,
        }),
      );
      localStorage.removeItem('results-storage');
    },
    { id: jobId, dataConfig: opts.dataConfig ?? null },
  );
  await page.goto(urlPath);
  const skip = page.getByRole('button', { name: /skip tour/i });
  if (await skip.isVisible({ timeout: 2_000 }).catch(() => false)) await skip.click();
}

export async function openComparison(page: Page, jobId: string, opts: OpenOptions = {}) {
  await openDashboard(page, jobId, '/dashboard/comparison', opts);
  await expect(page.getByText('Summary Statistics', { exact: true })).toBeVisible({ timeout: 60_000 });
}

/** Open the Backtest dashboard tab on `jobId` (it is no longer a Model Comparison sub-tab). */
export async function openBacktestTab(page: Page, jobId: string, opts: OpenOptions = {}) {
  await openDashboard(page, jobId, '/dashboard/backtest', opts);
  await expect(page.getByText('Vintage Backtesting', { exact: true })).toBeVisible({ timeout: 60_000 });
}

/** The bordered panel (CollapsiblePanel or Card) whose header reads `title`. */
export function panelTitled(page: Page, title: string): Locator {
  return page
    .getByText(title, { exact: true })
    .first()
    .locator('xpath=ancestor::div[contains(@class,"rounded-lg") or contains(@class,"shadow-")][1]');
}

/**
 * Document-relative top edge of the first visible element whose OWN text
 * (its direct text nodes, ignoring child badges/icons) equals `title`.
 * Null when no such element is rendered.
 */
export async function topOf(page: Page, title: string): Promise<number | null> {
  return page.evaluate((wanted) => {
    let best: number | null = null;
    for (const el of Array.from(document.body.querySelectorAll('*'))) {
      const own = Array.from(el.childNodes)
        .filter((n) => n.nodeType === Node.TEXT_NODE)
        .map((n) => n.textContent ?? '')
        .join('')
        .replace(/\s+/g, ' ')
        .trim();
      if (own !== wanted) continue;
      const rect = (el as HTMLElement).getBoundingClientRect();
      if (rect.width === 0 && rect.height === 0) continue;
      const top = rect.top + window.scrollY;
      if (best === null || top < best) best = top;
    }
    return best;
  }, title);
}
