import { execFileSync } from 'node:child_process';
import { mkdirSync } from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { expect, type APIRequestContext, type Locator, type Page } from '@playwright/test';

/**
 * Shared set-up for the Signals acceptance specs.
 *
 * Data is the GDIST FVM generator (`_md/__data/generate_gdist_fvm_synthetic.py`):
 * - the as-of workflow runs it server-side ("Generated (planted and null)");
 * - the three tables of the Signals form are written by
 *   `react-dashboard/tests/acceptance_evo_notes_2026_11_w2/signals_gdist.py`,
 *   run through the venv `python` (override: E2E_PYTHON).
 * Nothing is stubbed: every run goes through the real backend.
 */

const HERE = path.dirname(fileURLToPath(import.meta.url));
const REPO = path.resolve(HERE, '../../../../..');
const BACKEND_ACCEPTANCE = path.join(REPO, 'react-dashboard/tests/acceptance_evo_notes_2026_11_w2');

export const GDIST_TARGET = 'target_gasoil_spread_m2m3';
export const GDIST_DRIVERS = ['diesel_crack', 'brent', 'crude_inventory_days', 'refinery_utilization', 'seasonal_factor'];

export const AS_OF_TABLES = ['asof-selection', 'asof-error-table', 'asof-direction-table', 'asof-signal-table', 'asof-trade'];

const THREE_TABLES_SCRIPT = `
import sys
sys.path.insert(0, sys.argv[1])
import signals_gdist
tables = signals_gdist.three_tables(sys.argv[3].split(","))
for name, frame in tables.items():
    frame.to_csv(f"{sys.argv[2]}/{name}.csv", index=False)
`;

/** Write fundamentals.csv, forwards.csv and settlements.csv for one generator plant into `dir`. */
export function writeThreeTables(dir: string): Record<'fundamentals' | 'forwards' | 'settlements', string> {
  mkdirSync(dir, { recursive: true });
  execFileSync(
    process.env.E2E_PYTHON || 'python',
    ['-c', THREE_TABLES_SCRIPT, BACKEND_ACCEPTANCE, dir, GDIST_DRIVERS.join(',')],
    { cwd: REPO, env: { ...process.env, PYTHONPATH: process.env.PYTHONPATH || REPO }, stdio: ['ignore', 'ignore', 'inherit'] },
  );
  return {
    fundamentals: path.join(dir, 'fundamentals.csv'),
    forwards: path.join(dir, 'forwards.csv'),
    settlements: path.join(dir, 'settlements.csv'),
  };
}

export async function openSignals(page: Page): Promise<void> {
  await page.goto('/dashboard/signals');
  await expect(page.getByTestId('signals-banner')).toBeVisible({ timeout: 120_000 });
  // The onboarding tour opens late on a cold Vite load and would cover the form.
  await page.getByRole('button', { name: /skip tour/i }).click({ timeout: 10_000 }).catch(() => {});
  await expect(page.getByRole('dialog')).toHaveCount(0);
}

/** Run the as-of workflow with the form's default settings and wait for both variants and their charts. */
export async function runAsofWithDefaults(page: Page): Promise<void> {
  await expect(page.getByTestId('asof-run')).toBeEnabled({ timeout: 30_000 });
  await page.getByTestId('asof-run').click();
  await expect(page.getByTestId('asof-comparison')).toBeVisible({ timeout: 1_500_000 });
  await expect(page.getByTestId('asof-error')).toHaveCount(0);
  await expect
    .poll(() => page.locator('[data-testid^="signal-chart-planted-"] .js-plotly-plot').count(), { timeout: 120_000 })
    .toBe(8);
}

/** Collect the ids of the files the page uploads from here on, so a spec can delete them afterwards. */
export function trackUploads(page: Page): string[] {
  const ids: string[] = [];
  page.on('response', (response) => {
    if (response.request().method() !== 'POST' || !response.url().endsWith('/api/data/upload')) return;
    response
      .json()
      .then((body: { file_id?: string }) => {
        if (body.file_id) ids.push(body.file_id);
      })
      .catch(() => undefined);
  });
  return ids;
}

export async function removeUploads(request: APIRequestContext, ids: string[]): Promise<void> {
  for (const id of ids) {
    await request.delete(`/api/data/datasets/${id}?delete_data=true`).catch(() => undefined);
  }
}

/** Upload the three GDIST tables, fill the form and run the signals job. */
export async function runThreeTableSignals(
  page: Page,
  tables: Record<'fundamentals' | 'forwards' | 'settlements', string>,
): Promise<void> {
  await page.getByTestId('signals-file-fundamentals').setInputFiles(tables.fundamentals);
  await page.getByTestId('signals-file-forwards').setInputFiles(tables.forwards);
  await page.getByTestId('signals-file-settlements').setInputFiles(tables.settlements);
  await page.getByTestId('signals-target').fill(GDIST_TARGET);
  await page.getByTestId('signals-drivers').fill(GDIST_DRIVERS.join(', '));
  await page.getByTestId('signals-product-type').selectOption('spread');
  await page.getByTestId('signals-run').click();
  await expect(page.getByTestId('signals-summary')).toBeVisible({ timeout: 300_000 });
  await expect
    .poll(() => page.locator('[data-testid^="signal-chart-"]:not([data-testid*="planted"]):not([data-testid*="null"]) .js-plotly-plot').count(), {
      timeout: 120_000,
    })
    .toBe(4);
}

export interface CellGap {
  gap: number;
  left: string;
  right: string;
}

/**
 * Horizontal gap, in pixels, between the text of each pair of neighbouring cells in a table
 * (header row included). A gap near zero means two values read as one, as in "4.0240.738".
 */
export function cellGaps(table: Locator): Promise<CellGap[]> {
  return table.evaluate((el) => {
    const out: Array<{ gap: number; left: string; right: string }> = [];
    for (const row of Array.from(el.querySelectorAll('tr'))) {
      const boxes = Array.from(row.children).map((cell) => {
        const range = document.createRange();
        range.selectNodeContents(cell);
        const rects = Array.from(range.getClientRects()).filter((r) => r.width > 0);
        if (rects.length === 0) return null;
        return {
          left: Math.min(...rects.map((r) => r.left)),
          right: Math.max(...rects.map((r) => r.right)),
          text: (cell.textContent ?? '').trim(),
        };
      });
      for (let i = 0; i + 1 < boxes.length; i += 1) {
        const a = boxes[i];
        const b = boxes[i + 1];
        if (a && b) out.push({ gap: Math.round((b.left - a.right) * 10) / 10, left: a.text, right: b.text });
      }
    }
    return out;
  });
}

/**
 * How far a table reaches past the right edge of the card it sits in, in pixels.
 * A table inside its own horizontal scroller counts by the scroller's edge.
 */
export function overhang(table: Locator, cardTestId: string): Promise<number> {
  return table.evaluate((el, id) => {
    const card = el.closest(`[data-testid="${id}"]`);
    if (!card) throw new Error(`table is not inside ${id}`);
    let edge: Element = el;
    for (let node = el.parentElement; node && node !== card; node = node.parentElement) {
      const overflow = getComputedStyle(node).overflowX;
      if (overflow === 'auto' || overflow === 'scroll') {
        edge = node;
        break;
      }
    }
    return Math.round(edge.getBoundingClientRect().right - card.getBoundingClientRect().right);
  }, cardTestId);
}

export interface Box {
  left: number;
  right: number;
  top: number;
  bottom: number;
}

export function intersects(a: Box, b: Box): boolean {
  return a.left < b.right && b.left < a.right && a.top < b.bottom && b.top < a.bottom;
}

/** Bounding box of the first element matching `selector` inside a chart figure, or null. */
export function partBox(figure: Locator, selector: string): Promise<Box | null> {
  return figure.evaluate((el, sel) => {
    const part = el.querySelector(sel);
    if (!part) return null;
    const r = part.getBoundingClientRect();
    return { left: r.left, right: r.right, top: r.top, bottom: r.bottom };
  }, selector);
}

/** Pick one of the dashboard's theme presets from the header's colour palette menu. */
export async function choosePreset(page: Page, preset: 'dark' | 'light' | 'bp'): Promise<void> {
  await page.getByRole('button', { name: /^Colour palette:/ }).click();
  await page.getByTestId(`theme-preset-${preset}`).click();
  await expect(page.locator('html')).toHaveAttribute('data-theme-preset', preset);
}

/** WCAG contrast ratio between an element's text colour and its own background colour. */
export function textOnFillContrast(element: Locator): Promise<number> {
  return element.evaluate((el) => {
    const canvas = document.createElement('canvas');
    canvas.width = 1;
    canvas.height = 1;
    const ctx = canvas.getContext('2d', { willReadFrequently: true });
    if (!ctx) throw new Error('no 2d canvas');
    const channels = (colour: string): number[] => {
      ctx.clearRect(0, 0, 1, 1);
      ctx.fillStyle = colour;
      ctx.fillRect(0, 0, 1, 1);
      const [r, g, b, a] = Array.from(ctx.getImageData(0, 0, 1, 1).data);
      if (a < 250) throw new Error(`colour is not opaque: ${colour}`);
      return [r, g, b];
    };
    const luminance = (rgb: number[]): number => {
      const [r, g, b] = rgb.map((v) => {
        const c = v / 255;
        return c <= 0.03928 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4;
      });
      return 0.2126 * r + 0.7152 * g + 0.0722 * b;
    };
    const style = getComputedStyle(el);
    const text = luminance(channels(style.color));
    const fill = luminance(channels(style.backgroundColor));
    return (Math.max(text, fill) + 0.05) / (Math.min(text, fill) + 0.05);
  });
}
