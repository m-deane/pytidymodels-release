import { test, expect, type Page } from '@playwright/test';
import { readFileSync } from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

/**
 * G4: the Data tab splits into three vertical columns and the preview table
 * and panels are too cramped; the preview text is too large.
 *
 * Real backend, real repo data: react-dashboard/backend/sample_data/
 * refinery_margins.csv (1,920 rows, 20 columns). The file is stored through
 * /api/data/upload, the way the Data tab stores an upload, and loaded from the
 * Saved Datasets list.
 *
 * Before (sidebar open):
 *  - 1366x768: upload rail + one stage column, preview table 744px wide;
 *  - 1536x864: upload rail + preview + column roles side by side, preview
 *    table 412px wide (3 of 20 columns);
 *  - 1920x1080: the same three columns, preview table 522px wide;
 *  - each preview row was 65px tall because the date wrapped onto two lines at
 *    14px, so the fifth of the five preview rows was cut off;
 *  - the Bulk Delete button ran 61px past the edge of the Saved Datasets card.
 */
const __dirname = path.dirname(fileURLToPath(import.meta.url));
const REFINERY = path.resolve(__dirname, '../../../../backend/sample_data/refinery_margins.csv');

const VIEWPORTS = [
  { width: 1366, height: 768 },
  { width: 1536, height: 864 },
  { width: 1920, height: 1080 },
] as const;

async function openDataTab(page: Page) {
  await page.addInitScript(() => {
    try {
      localStorage.setItem(
        'onboarding-storage',
        JSON.stringify({ state: { hasSeenWizard: true, showWizard: false }, version: 0 }),
      );
    } catch {
      /* storage unavailable */
    }
  });
  await page.goto('/workflow/data');
  const skip = page.getByRole('button', { name: /skip tour/i });
  if (await skip.isVisible({ timeout: 2_000 }).catch(() => false)) await skip.click();
  await expect(page.getByTestId('data-upload-input')).toBeAttached({ timeout: 90_000 });
}

async function storeRefinery(page: Page): Promise<string> {
  const upload = await page.request.post('/api/data/upload', {
    multipart: {
      file: { name: 'refinery_margins.csv', mimeType: 'text/csv', buffer: readFileSync(REFINERY) },
    },
  });
  expect(upload.ok()).toBeTruthy();
  return (await upload.json()).file_id as string;
}

async function removeStored(page: Page, fileId: string) {
  await page.request.delete(`/api/data/datasets/${fileId}?delete_data=true`);
}

/** Load the stored dataset from the Saved Datasets list into the stage. */
async function loadSaved(page: Page, fileId: string) {
  const row = page.locator(`[title="file_id: ${fileId}"]`);
  await expect(row).toHaveCount(1, { timeout: 30_000 });
  await row.getByRole('button', { name: 'Load' }).click();
  await expect(page.getByLabel('Target variable (required)')).toBeVisible({ timeout: 60_000 });
  await expect(page.getByRole('table').first()).toBeVisible({ timeout: 30_000 });
}

/** Geometry of the preview table: its scroll area, rows and first date cell. */
async function measurePreview(page: Page) {
  return page.getByRole('table').first().evaluate((table) => {
    let wrap: HTMLElement | null = table.parentElement;
    while (wrap) {
      const cs = getComputedStyle(wrap);
      if (/(auto|scroll)/.test(`${cs.overflowX} ${cs.overflowY}`)) break;
      wrap = wrap.parentElement;
    }
    const area = (wrap ?? table).getBoundingClientRect();
    const rows = Array.from(table.querySelectorAll('tbody tr'));
    const rowsFullyShown = rows.filter((tr) => {
      const r = tr.getBoundingClientRect();
      return r.top >= area.top - 1 && r.bottom <= area.bottom + 1;
    }).length;
    const cell = table.querySelector('tbody td') as HTMLElement;
    const range = document.createRange();
    range.selectNodeContents(cell);
    const lineTops = new Set(Array.from(range.getClientRects()).map((r) => Math.round(r.top)));
    return {
      width: (wrap ?? table).clientWidth,
      rows: rows.length,
      rowsFullyShown,
      firstCellText: cell.textContent ?? '',
      firstCellLines: lineTops.size,
      cellFontPx: parseFloat(getComputedStyle(cell).fontSize),
    };
  });
}

test.describe('ACCEPT-GLOBAL-G4', () => {
  test('the preview table is not squeezed when the window gets wider', async ({ page }) => {
    test.setTimeout(180_000);
    await page.setViewportSize(VIEWPORTS[0]);
    const fileId = await storeRefinery(page);
    try {
      await openDataTab(page);
      await loadSaved(page, fileId);
      const widths: number[] = [];
      for (const viewport of VIEWPORTS) {
        await page.setViewportSize(viewport);
        await page.waitForTimeout(600);
        widths.push((await measurePreview(page)).width);
      }
      console.log(`[data-tab-layout] preview widths at 1366/1536/1920: ${widths.join(' / ')}`);
      // A 20 column table needs room at every desktop width...
      for (const width of widths) expect(width).toBeGreaterThanOrEqual(700);
      // ...and a wider window never makes it narrower.
      expect(widths[1]).toBeGreaterThanOrEqual(widths[0]);
      expect(widths[2]).toBeGreaterThanOrEqual(widths[1]);
    } finally {
      await removeStored(page, fileId);
    }
  });

  test('the five preview rows are all shown, one line each, in the compact table size', async ({ page }) => {
    test.setTimeout(180_000);
    await page.setViewportSize(VIEWPORTS[1]);
    const fileId = await storeRefinery(page);
    try {
      await openDataTab(page);
      await loadSaved(page, fileId);
      const preview = await measurePreview(page);
      console.log(`[data-tab-layout] ${JSON.stringify(preview)}`);
      expect(preview.rows).toBe(5);
      expect(preview.rowsFullyShown).toBe(5);
      // The date in the first column stays on one line.
      expect(preview.firstCellText).toMatch(/^2006-01-01/);
      expect(preview.firstCellLines).toBe(1);
      // Dense tables elsewhere in the dashboard use 12px cells.
      expect(preview.cellFontPx).toBeLessThanOrEqual(13);
    } finally {
      await removeStored(page, fileId);
    }
  });

  test('the Saved Datasets controls stay inside their card', async ({ page }) => {
    test.setTimeout(180_000);
    await page.setViewportSize(VIEWPORTS[1]);
    const fileId = await storeRefinery(page);
    try {
      await openDataTab(page);
      const bulk = page.getByRole('button', { name: 'Bulk Delete' });
      await expect(bulk).toBeVisible({ timeout: 30_000 });
      const edges = await bulk.evaluate((button) => {
        let card: HTMLElement | null = button.parentElement;
        while (card && !/Saved Datasets/.test(card.textContent ?? '')) card = card.parentElement;
        return {
          button: Math.round(button.getBoundingClientRect().right),
          card: card ? Math.round(card.getBoundingClientRect().right) : null,
        };
      });
      expect(edges.card).not.toBeNull();
      expect(edges.button).toBeLessThanOrEqual(edges.card! + 1);
    } finally {
      await removeStored(page, fileId);
    }
  });
});
