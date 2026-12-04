import { execFileSync } from 'node:child_process';
import { readFileSync } from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { expect, type APIRequestContext, type Locator, type Page } from '@playwright/test';

/**
 * Shared set-up for the Explore acceptance specs.
 *
 * Data is the dashboard's own sample files (`react-dashboard/backend/sample_data`),
 * uploaded through the Data tab the way a user uploads a CSV. The as-of table
 * comes from the GDIST generator (`_md/__data/generate_gdist_fvm_synthetic.py`),
 * turned into vintages by `py_backtest.vintage_utils.create_vintage_data`; it
 * runs through the venv `python` (override: E2E_PYTHON).
 */

const HERE = path.dirname(fileURLToPath(import.meta.url));
const REPO = path.resolve(HERE, '../../../../..');
const SAMPLE_DIR = path.join(REPO, 'react-dashboard/backend/sample_data');
const GDIST_GENERATOR = path.join(REPO, '_md/__data/generate_gdist_fvm_synthetic.py');

export const REFINERY = path.join(SAMPLE_DIR, 'refinery_margins.csv');
export const JODI = path.join(SAMPLE_DIR, 'jodi_crude_production.csv');

export const REFINERY_COUNTRIES = [
  'Algeria',
  'Denmark',
  'Germany',
  'Italy',
  'Netherlands',
  'Norway',
  'Romania',
  'Russian Federation',
  'Turkey',
  'United Kingdom',
];

export interface CsvUpload {
  name: string;
  mimeType: string;
  buffer: Buffer;
}

/** Rows of a comma-separated sample file (no quoted fields in these files). */
export function readCsv(file: string): { header: string[]; rows: string[][] } {
  const lines = readFileSync(file, 'utf8').trim().split(/\r?\n/);
  return { header: lines[0].split(','), rows: lines.slice(1).map((line) => line.split(',')) };
}

/**
 * jodi_crude_production.csv reshaped to one row per month and one column per
 * country. Values are untouched; a country that did not report a month has an
 * empty cell, exactly as a pivot of the file leaves it.
 */
export function jodiWide(countries: string[]): { upload: CsvUpload; table: Array<Record<string, string>> } {
  const { header, rows } = readCsv(JODI);
  const dateIdx = header.indexOf('date');
  const countryIdx = header.indexOf('country');
  const valueIdx = header.indexOf('value');
  const byDate = new Map<string, Record<string, string>>();
  for (const row of rows) {
    if (!countries.includes(row[countryIdx])) continue;
    const entry = byDate.get(row[dateIdx]) ?? { date: row[dateIdx] };
    entry[row[countryIdx]] = row[valueIdx];
    byDate.set(row[dateIdx], entry);
  }
  const table = [...byDate.values()].sort((a, b) => a.date.localeCompare(b.date));
  const lines = [
    ['date', ...countries].join(','),
    ...table.map((entry) => [entry.date, ...countries.map((c) => entry[c] ?? '')].join(',')),
  ];
  return {
    upload: { name: 'jodi_crude_by_country.csv', mimeType: 'text/csv', buffer: Buffer.from(`${lines.join('\n')}\n`) },
    table,
  };
}

const GDIST_VINTAGE_SCRIPT = `
import importlib.util, sys
import pandas as pd
spec = importlib.util.spec_from_file_location("gdist_gen", sys.argv[1])
gen = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gen)
from py_backtest.vintage_utils import create_vintage_data
feats = ["brent", "diesel_crack", "crude_inventory_days", "refinery_utilization", "demand_index"]
target = "target_gasoil_spread_m2m3"
daily = gen.generate_synthetic_data(n_samples=1461, random_seed=42, n_groups=2, start_date="2020-01-01")
d = daily[daily["group"] == "GOE_NW"].copy()
d["date"] = d["date"].dt.to_period("M").dt.to_timestamp()
monthly = d.groupby("date")[feats + [target]].mean().reset_index()
table = create_vintage_data(monthly, date_column="date", n_revisions=2, revision_std=0.02,
                            revision_lag="1 month", seed=42)
table["as_of_date"] = table["as_of_date"] + pd.DateOffset(months=1)
sys.stdout.write(table.sort_values(["date", "as_of_date"]).to_csv(index=False))
`;

/** GDIST generator output for one plant as a vintage (as-of) table: 48 months, two vintages each. */
export function gdistAsOf(): CsvUpload {
  const python = process.env.E2E_PYTHON || 'python';
  const csv = execFileSync(python, ['-c', GDIST_VINTAGE_SCRIPT, GDIST_GENERATOR], {
    cwd: REPO,
    maxBuffer: 32 * 1024 * 1024,
  });
  return { name: 'gdist_asof.csv', mimeType: 'text/csv', buffer: Buffer.from(csv) };
}

async function skipTour(page: Page) {
  const skip = page.getByRole('button', { name: /skip tour/i });
  if (await skip.isVisible({ timeout: 2_000 }).catch(() => false)) await skip.click();
}

/** Upload a CSV on the Data tab; returns the stored file id. */
export async function uploadOnDataTab(page: Page, file: string | CsvUpload): Promise<string> {
  await page.addInitScript(() => {
    try {
      if (sessionStorage.getItem('__explore_seeded')) return;
      sessionStorage.setItem('__explore_seeded', '1');
      localStorage.setItem(
        'onboarding-storage',
        JSON.stringify({ state: { hasSeenWizard: true, showWizard: false }, version: 0 }),
      );
    } catch {
      /* storage unavailable */
    }
  });
  await page.goto('/workflow/data');
  await skipTour(page);
  const input = page.getByTestId('data-upload-input');
  await expect(input).toBeAttached({ timeout: 90_000 });
  await input.setInputFiles(file);
  await page.waitForFunction(
    () => {
      try {
        const parsed = JSON.parse(localStorage.getItem('workflow-storage') ?? '{}');
        return Boolean(parsed?.state?.dataConfig?.selectedFileId);
      } catch {
        return false;
      }
    },
    undefined,
    { timeout: 60_000 },
  );
  await expect(page.getByLabel('Target variable (required)')).toBeVisible({ timeout: 60_000 });
  return page.evaluate(
    () => JSON.parse(localStorage.getItem('workflow-storage') ?? '{}').state.dataConfig.selectedFileId as string,
  );
}

export async function removeStored(request: APIRequestContext, fileId: string | null) {
  if (!fileId) return;
  await request.delete(`/api/data/datasets/${fileId}?delete_data=true`).catch(() => undefined);
}

/** Go from the Data tab to Data Exploration through the sidebar and wait for its charts. */
export async function openExplore(page: Page) {
  await page.locator('button[data-nav-id="explore"]').first().click({ timeout: 30_000 });
  await expect(page).toHaveURL(/\/exploration/);
  await expect(page.getByText('Scatter Plot Explorer').first()).toBeVisible({ timeout: 60_000 });
  // The charts redraw once the full table arrives from the backend.
  await page.waitForLoadState('networkidle').catch(() => undefined);
  await page.waitForTimeout(1_500);
}

/**
 * The card whose header's own text matches `pattern` (child badges and
 * controls ignored). The card is tagged so later calls return the same node.
 */
export async function chartCard(page: Page, key: string, pattern: RegExp): Promise<Locator> {
  const found = await page.evaluate(
    ({ source, flags, tag }) => {
      const wanted = new RegExp(source, flags);
      for (const el of Array.from(document.querySelectorAll('#main-content *'))) {
        const own = Array.from(el.childNodes)
          .filter((n) => n.nodeType === Node.TEXT_NODE)
          .map((n) => n.textContent ?? '')
          .join(' ')
          .replace(/\s+/g, ' ')
          .trim();
        if (!own || !wanted.test(own)) continue;
        let card: HTMLElement | null = el as HTMLElement;
        while (card && !String(card.className).includes('shadow-[var(--shadow-md)]')) card = card.parentElement;
        if (!card) continue;
        card.setAttribute('data-accept-card', tag);
        return true;
      }
      return false;
    },
    { source: pattern.source, flags: pattern.flags, tag: key },
  );
  expect(found, `a card headed ${pattern}`).toBeTruthy();
  return page.locator(`[data-accept-card="${key}"]`);
}

export function scatterCard(page: Page): Promise<Locator> {
  return chartCard(page, 'scatter', /^Scatter Plot Explorer$/);
}

/** The form control (select or input) that carries `label` inside `scope`. */
export function control(scope: Locator, label: RegExp): Locator {
  const labelled = scope.getByLabel(label);
  const beside = scope
    .locator('label')
    .filter({ hasText: label })
    .locator('xpath=..')
    .locator('select, input');
  return labelled.or(beside).first();
}

export interface TraceSummary {
  name: string;
  type: string;
  mode: string;
  x: Array<number | string | null>;
  y: Array<number | string | null>;
  xaxis: string;
  dimensions: number;
}

export interface PlotSummary {
  traces: TraceSummary[];
  /** Facet titles: the layout annotations, in order. */
  annotations: string[];
}

/** Data and facet titles of the first Plotly chart inside `scope`. */
export async function readPlot(scope: Locator): Promise<PlotSummary> {
  const plot = scope.locator('.js-plotly-plot').first();
  await expect(plot).toBeVisible({ timeout: 30_000 });
  return plot.evaluate((el) => {
    const gd = el as unknown as {
      data?: Array<Record<string, unknown>>;
      layout?: { annotations?: Array<{ text?: string }> };
    };
    const day = (v: unknown) => {
      if (v instanceof Date) {
        const pad = (n: number) => String(n).padStart(2, '0');
        return `${v.getFullYear()}-${pad(v.getMonth() + 1)}-${pad(v.getDate())}`;
      }
      return v as number | string | null;
    };
    const list = (v: unknown) => (Array.isArray(v) || ArrayBuffer.isView(v) ? Array.from(v as ArrayLike<unknown>).map(day) : []);
    return {
      traces: (gd.data ?? []).map((t) => ({
        name: String(t.name ?? ''),
        type: String(t.type ?? ''),
        mode: String(t.mode ?? ''),
        x: list(t.x),
        y: list(t.y),
        xaxis: String(t.xaxis ?? 'x'),
        dimensions: Array.isArray(t.dimensions) ? t.dimensions.length : 0,
      })),
      annotations: (gd.layout?.annotations ?? []).map((a) => String(a.text ?? '')),
    };
  });
}

export interface Panel {
  title: string;
  /** Observations drawn in the panel (marker traces only). */
  points: number;
  /** Names of the marker traces drawn in the panel. */
  series: string[];
}

/**
 * The facet panels inside `scope`, whichever way they are drawn: subplots of
 * one Plotly chart (one x axis per panel, titled by an annotation) or one
 * small chart per panel (titled by the chart or the text above it).
 */
export async function readPanels(scope: Locator): Promise<Panel[]> {
  await expect(scope.locator('.js-plotly-plot').first()).toBeVisible({ timeout: 30_000 });
  return scope.evaluate((el) => {
    type Trace = { type?: string; mode?: string; name?: string; x?: ArrayLike<unknown>; xaxis?: string };
    type Graph = HTMLElement & {
      data?: Trace[];
      layout?: { title?: string | { text?: string }; annotations?: Array<{ text?: string; xref?: string }> };
    };
    const isMarker = (t: Trace) =>
      String(t.type ?? 'scatter').startsWith('scatter') && String(t.mode ?? '').includes('markers');
    const plots = Array.from(el.querySelectorAll('.js-plotly-plot')) as Graph[];
    const panels: Array<{ title: string; points: number; series: string[] }> = [];
    if (plots.length > 1) {
      for (const gd of plots) {
        const traces = (gd.data ?? []).filter(isMarker);
        const layoutTitle = typeof gd.layout?.title === 'string' ? gd.layout.title : gd.layout?.title?.text;
        const first = gd.parentElement?.firstElementChild;
        const above = first && first !== gd ? first.textContent : '';
        panels.push({
          title: String(layoutTitle || gd.layout?.annotations?.[0]?.text || above || '').trim(),
          points: traces.reduce((sum, t) => sum + (t.x?.length ?? 0), 0),
          series: traces.map((t) => String(t.name ?? '')),
        });
      }
      return panels;
    }
    const gd = plots[0];
    const byAxis = new Map<string, Trace[]>();
    for (const t of (gd?.data ?? []).filter(isMarker)) {
      const axis = String(t.xaxis ?? 'x');
      byAxis.set(axis, [...(byAxis.get(axis) ?? []), t]);
    }
    for (const [axis, traces] of byAxis) {
      const note = (gd.layout?.annotations ?? []).find((a) => String(a.xref ?? '').split(' ')[0] === axis);
      panels.push({
        title: String(note?.text ?? '').trim(),
        points: traces.reduce((sum, t) => sum + (t.x?.length ?? 0), 0),
        series: traces.map((t) => String(t.name ?? '')),
      });
    }
    return panels;
  });
}

/** Marker traces only (the plotted observations, not trend or reference lines). */
export function markerTraces(plot: PlotSummary): TraceSummary[] {
  return plot.traces.filter((t) => t.type.startsWith('scatter') && t.mode.includes('markers'));
}

export const PREDICTORS = ['brent', 'dubai', 'wti', 'brent_cracking_nw_europe'];

/** One linear model on Algeria's rows of refinery_margins.csv, run through the real backend. */
export async function runAlgeriaLinear(request: APIRequestContext): Promise<{ jobId: string; fileId: string }> {
  const { header, rows } = readCsv(REFINERY);
  const countryIdx = header.indexOf('country');
  const strip = (cells: string[]) => cells.filter((_, i) => i !== countryIdx);
  const lines = [
    strip(header).join(','),
    ...rows.filter((r) => r[countryIdx] === 'Algeria').map((r) => strip(r).join(',')),
  ];
  const upload = await request.post('/api/data/upload', {
    multipart: {
      file: { name: 'refinery_algeria.csv', mimeType: 'text/csv', buffer: Buffer.from(`${lines.join('\n')}\n`) },
    },
  });
  expect(upload.ok(), await upload.text()).toBeTruthy();
  const { file_id: fileId } = await upload.json();

  const run = await request.post('/api/workflow/run', {
    data: {
      data_file_id: fileId,
      column_roles: { target: 'refinery_kbd', date: 'date', predictors: PREDICTORS },
      split_config: { type: 'initial_time_split', prop: 0.8 },
      recipes: [{ name: 'base', formula: `refinery_kbd ~ ${PREDICTORS.join(' + ')}`, steps: [] }],
      models: [{ name: 'Linear Regression', model_type: 'linear_reg', engine: 'sklearn', params: {} }],
      workflow_set: { mode: 'cross', fit_mode: 'standard', per_group_prep: true },
      tuning: { method: 'none' },
      cv: { type: 'vfold_cv', v: 2, enabled: false },
      metrics: { primary: 'rmse', all: ['rmse', 'mae', 'rsq'] },
      execution: { n_jobs: 1, generate_shap: false, random_seed: 1 },
    },
  });
  expect(run.ok(), await run.text()).toBeTruthy();
  const { job_id: jobId } = await run.json();

  let status = 'pending';
  for (let attempt = 0; attempt < 150; attempt += 1) {
    const poll = await request.get(`/api/workflow/status/${jobId}`);
    status = (await poll.json()).status;
    if (['completed', 'completed_with_errors', 'failed', 'cancelled'].includes(status)) break;
    await new Promise((r) => setTimeout(r, 2_000));
  }
  expect(status === 'completed' || status === 'completed_with_errors', status).toBeTruthy();
  return { jobId: jobId as string, fileId: fileId as string };
}

/** Open Model Details on `jobId` as the only run in history. */
export async function openModelDetails(page: Page, jobId: string) {
  await page.addInitScript((id) => {
    if (sessionStorage.getItem('__explore_models_seeded')) return;
    sessionStorage.setItem('__explore_models_seeded', '1');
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
  await page.goto('/dashboard/details');
  await skipTour(page);
  await expect(page.getByText('Selected Model', { exact: true })).toBeVisible({ timeout: 60_000 });
}
