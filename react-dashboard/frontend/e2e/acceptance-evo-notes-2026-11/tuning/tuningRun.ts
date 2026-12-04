import { readFileSync } from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { expect, type APIRequestContext, type Locator, type Page } from '@playwright/test';

/**
 * Shared set-up for the Tuning acceptance specs: upload real repo data
 * (`_md/__data/refinery_margins.csv`, rows filtered by country, values
 * untouched), run a real `tune_grid` job through the backend, then open the
 * Tuning tab on that job as a returning user would (history entry in storage).
 */

const HERE = path.dirname(fileURLToPath(import.meta.url));
const REFINERY = path.resolve(HERE, '../../../../../_md/__data/refinery_margins.csv');

export const PREDICTORS = ['brent', 'dubai', 'wti', 'brent_cracking_nw_europe'];
const FORMULA = `refinery_kbd ~ ${PREDICTORS.join(' + ')}`;

export interface ModelConfig {
  name: string;
  model_type: string;
  engine: string;
  params: Record<string, unknown>;
}

/** linear_reg tuning penalty + mixture, boost_tree tuning trees. */
export const LINEAR_AND_BOOST: ModelConfig[] = [
  {
    name: 'Linear Regression',
    model_type: 'linear_reg',
    engine: 'sklearn',
    params: {
      penalty: { type: 'tune', range: [0.001, 1.0], scale: 'log' },
      mixture: { type: 'tune', range: [0.0, 1.0] },
    },
  },
  {
    name: 'Boosted Tree',
    model_type: 'boost_tree',
    engine: 'xgboost',
    params: { trees: { type: 'tune', range: [50, 200], scale: 'linear' } },
  },
];

/** Two tree models that both tune `trees`, so every workflow has values for it. */
export const TWO_TREE_MODELS: ModelConfig[] = [
  {
    name: 'Random Forest',
    model_type: 'rand_forest',
    engine: 'sklearn',
    params: { trees: { type: 'tune', range: [50, 200], scale: 'linear' } },
  },
  {
    name: 'Boosted Tree',
    model_type: 'boost_tree',
    engine: 'xgboost',
    params: { trees: { type: 'tune', range: [50, 200], scale: 'linear' } },
  },
];

/** Rows of refinery_margins.csv for the given countries. */
function refineryCsv(countries: string[], dropCountry: boolean): Buffer {
  const lines = readFileSync(REFINERY, 'utf8').trim().split(/\r?\n/);
  const header = lines[0].split(',');
  const countryIdx = header.indexOf('country');
  const keep = lines.slice(1).filter((line) => countries.includes(line.split(',')[countryIdx]));
  const strip = (cells: string[]) => (dropCountry ? cells.filter((_, i) => i !== countryIdx) : cells);
  const out = [strip(header).join(','), ...keep.map((l) => strip(l.split(',')).join(','))];
  return Buffer.from(`${out.join('\n')}\n`, 'utf8');
}

export async function runTuningJob(
  request: APIRequestContext,
  opts: { countries: string[]; fitMode: 'standard' | 'nested'; models: ModelConfig[] },
): Promise<string> {
  const grouped = opts.fitMode !== 'standard';
  const upload = await request.post('/api/data/upload', {
    multipart: {
      file: {
        name: `refinery_tuning_${opts.countries.join('_').toLowerCase()}.csv`,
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
      models: opts.models,
      workflow_set: { mode: 'cross', fit_mode: opts.fitMode, per_group_prep: true },
      tuning: { method: 'tune_grid', grid_levels: 3 },
      cv: { type: 'vfold_cv', v: 3, enabled: true },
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
    await new Promise((r) => setTimeout(r, 2000));
  }
  expect(status === 'completed' || status === 'completed_with_errors', status).toBeTruthy();

  const landscape = await request.get(`/api/results/${jobId}/tune_landscape`);
  expect(landscape.ok(), await landscape.text()).toBeTruthy();
  expect((await landscape.json()).available, 'run produced a tuning landscape').toBe(true);
  return jobId as string;
}

/** Open the Tuning tab on `jobId` (the only run in history) in the given theme. */
export async function openTuning(page: Page, jobId: string, theme: 'dark' | 'light'): Promise<void> {
  await page.addInitScript(
    ([id, mode]) => {
      if (sessionStorage.getItem('__tuning_seeded')) return;
      sessionStorage.setItem('__tuning_seeded', '1');
      localStorage.setItem(
        'onboarding-storage',
        JSON.stringify({ state: { hasSeenWizard: true, showWizard: false }, version: 0 }),
      );
      localStorage.setItem(
        'orbital-theme',
        JSON.stringify({ state: { theme: 'ayuemerald', goldHighlights: false }, version: 0 }),
      );
      localStorage.setItem(
        'theme-storage',
        JSON.stringify({ state: { theme: mode, presetId: mode, presetLocked: false }, version: 1 }),
      );
      localStorage.setItem(
        'workflow-storage',
        JSON.stringify({
          state: {
            workflowHistory: [
              {
                id,
                name: 'Refinery tuning',
                timestamp: new Date().toISOString(),
                status: 'completed',
                duration: 1,
                numWorkflows: 2,
                numModels: 2,
                recipes: ['base'],
                models: [],
                tuningMethod: 'tune_grid',
              },
            ],
          },
          version: 0,
        }),
      );
      localStorage.removeItem('results-storage');
    },
    [jobId, theme] as const,
  );
  await page.goto('/dashboard/tuning');
  const skip = page.getByRole('button', { name: /skip tour/i });
  if (await skip.isVisible({ timeout: 2_000 }).catch(() => false)) await skip.click();
  await expect(page.getByText('Hyperparameter Tuning Results')).toBeVisible({ timeout: 60_000 });
  await expect(page.locator('.js-plotly-plot').first()).toBeVisible({ timeout: 60_000 });
}

/** Switch the persisted dashboard theme and reload the page. */
export async function switchTheme(page: Page, theme: 'dark' | 'light'): Promise<void> {
  await page.evaluate((mode) => {
    localStorage.setItem(
      'theme-storage',
      JSON.stringify({ state: { theme: mode, presetId: mode, presetLocked: false }, version: 1 }),
    );
  }, theme);
  await page.reload();
  await expect(page.getByText('Hyperparameter Tuning Results')).toBeVisible({ timeout: 60_000 });
  await expect(page.locator('.js-plotly-plot').first()).toBeVisible({ timeout: 60_000 });
}

/** The card that holds the main tuning chart (the one with the parameter picker). */
export function mainChartCard(page: Page): Locator {
  return page
    .getByRole('combobox', { name: 'Parameter to plot' })
    .locator('xpath=ancestor::div[contains(@class,"shadow-[var(--shadow-md)]")][1]');
}

export interface ChartReadability {
  title: string;
  background: string;
  backgroundLuminance: number;
  worstText: string;
  worstContrast: number;
  textCount: number;
}

/**
 * For every rendered Plotly chart: the colour actually behind it (paper, or the
 * first opaque ancestor when the paper is transparent) and the lowest WCAG
 * contrast ratio of any visible SVG text (titles, axis titles, tick labels,
 * parcoords labels, colourbar ticks) against that background.
 */
export async function chartReadability(page: Page): Promise<ChartReadability[]> {
  await page.waitForTimeout(800);
  return page.evaluate(() => {
    type Rgba = { r: number; g: number; b: number; a: number };
    const parse = (value: string): Rgba | null => {
      const m = value.match(/rgba?\(([^)]+)\)/);
      if (!m) return null;
      const p = m[1].split(/[\s,/]+/).filter(Boolean).map(Number);
      return { r: p[0], g: p[1], b: p[2], a: p.length > 3 ? p[3] : 1 };
    };
    const channel = (v: number) => {
      const s = v / 255;
      return s <= 0.03928 ? s / 12.92 : ((s + 0.055) / 1.055) ** 2.4;
    };
    const lum = (c: Rgba) => 0.2126 * channel(c.r) + 0.7152 * channel(c.g) + 0.0722 * channel(c.b);
    const ratio = (a: Rgba, b: Rgba) => {
      const [hi, lo] = [lum(a), lum(b)].sort((x, y) => y - x);
      return (hi + 0.05) / (lo + 0.05);
    };
    const effectiveBg = (start: Element | null): Rgba => {
      for (let n: Element | null = start; n && n !== document.documentElement; n = n.parentElement) {
        const c = parse(getComputedStyle(n).backgroundColor || '');
        if (c && c.a > 0.5) return c;
      }
      return parse(getComputedStyle(document.body).backgroundColor) ?? { r: 255, g: 255, b: 255, a: 1 };
    };
    const out: ChartReadability[] = [];
    for (const gd of Array.from(document.querySelectorAll('.js-plotly-plot'))) {
      const rect = gd.getBoundingClientRect();
      if (rect.width === 0 || rect.height === 0) continue;
      const bg = effectiveBg(gd.querySelector('svg.main-svg'));
      let worst = Infinity;
      let worstText = '';
      let count = 0;
      for (const t of Array.from(gd.querySelectorAll('svg text'))) {
        const label = (t.textContent || '').trim();
        if (!label || t.closest('.hoverlayer')) continue;
        const style = getComputedStyle(t);
        if (style.display === 'none' || style.visibility === 'hidden' || Number(style.opacity) === 0) continue;
        const fill = parse(style.fill || '');
        if (!fill) continue;
        count += 1;
        const r = ratio(fill, bg);
        if (r < worst) {
          worst = r;
          worstText = `${label} (${style.fill})`;
        }
      }
      // eslint-disable-next-line @typescript-eslint/no-explicit-any
      const full = (gd as any)._fullLayout;
      out.push({
        title: String(full?.title?.text ?? ''),
        background: `rgb(${bg.r}, ${bg.g}, ${bg.b})`,
        backgroundLuminance: lum(bg),
        worstText,
        worstContrast: worst,
        textCount: count,
      });
    }
    return out;
  });
}
