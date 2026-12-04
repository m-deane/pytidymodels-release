import { expect, test } from '@playwright/test';

import {
  LINEAR_AND_BOOST,
  chartReadability,
  openTuning,
  runTuningJob,
  switchTheme,
  type ChartReadability,
} from './tuningRun';

/**
 * T1: on the dark theme the Tuning charts must be dark charts whose text is
 * readable. Every chart is checked for (a) the colour actually painted behind
 * it and (b) the WCAG contrast of every visible SVG label against that colour.
 * The same charts must stay readable after switching to the light theme.
 */

const AA = 4.5;

function describeCharts(charts: ChartReadability[]): string {
  return charts
    .map(
      (c) =>
        `"${c.title}": bg ${c.background} (L=${c.backgroundLuminance.toFixed(3)}), ` +
        `worst text ${c.worstText} contrast ${c.worstContrast.toFixed(2)} over ${c.textCount} labels`,
    )
    .join('\n');
}

function expectDarkAndReadable(charts: ChartReadability[]) {
  expect(charts.length, 'Tuning tab rendered no charts').toBeGreaterThan(0);
  for (const chart of charts) {
    expect(chart.textCount, describeCharts([chart])).toBeGreaterThan(0);
    expect(chart.backgroundLuminance, `dark theme painted a light chart:\n${describeCharts([chart])}`).toBeLessThan(0.2);
    expect(chart.worstContrast, `unreadable chart text on dark theme:\n${describeCharts([chart])}`).toBeGreaterThanOrEqual(AA);
  }
}

function expectReadable(charts: ChartReadability[], theme: string) {
  expect(charts.length, 'Tuning tab rendered no charts').toBeGreaterThan(0);
  for (const chart of charts) {
    expect(chart.worstContrast, `unreadable chart text on ${theme} theme:\n${describeCharts([chart])}`).toBeGreaterThanOrEqual(AA);
  }
}

test.describe('T1 tuning charts follow the dark theme', () => {
  test.setTimeout(300_000);

  let jobId = '';
  test.beforeAll(async ({ request }) => {
    jobId = await runTuningJob(request, { countries: ['Norway'], fitMode: 'standard', models: LINEAR_AND_BOOST });
  });

  test('scatter and parameter-importance charts are dark and readable, and stay readable on light', async ({ page }) => {
    await openTuning(page, jobId, 'dark');
    await expect(page.getByText('Parameter Importance', { exact: true })).toBeVisible();
    const dark = await chartReadability(page);
    expect(dark.length, describeCharts(dark)).toBeGreaterThanOrEqual(2);
    expectDarkAndReadable(dark);

    await switchTheme(page, 'light');
    expectReadable(await chartReadability(page), 'light');
  });

  test('parallel-coordinates chart is dark and readable', async ({ page }) => {
    await openTuning(page, jobId, 'dark');
    await page.getByRole('button', { name: /parallel/i }).click();
    await expect(page.locator('.js-plotly-plot .parcoords').first()).toBeAttached({ timeout: 30_000 });
    expectDarkAndReadable(await chartReadability(page));
  });
});
