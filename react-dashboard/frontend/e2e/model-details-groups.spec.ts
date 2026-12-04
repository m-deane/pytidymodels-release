import {
  test,
  expect,
  type APIRequestContext,
  type Browser,
  type BrowserContext,
  type Page,
  type TestInfo,
} from '@playwright/test';
import {
  FORMULA,
  PREDICTORS,
  cardTitled,
  modelSelect,
  openExplain,
  openModelDetails,
  refineryCsv,
} from './acceptance-evo-notes-2026-11/models/modelsRun';

/**
 * Model Details for one group of a grouped run (refinery_margins.csv).
 *
 * Three runs of linear_reg + decision_tree:
 *  - global: one model for Algeria + Denmark, country as a predictor;
 *  - panel: a standard fit on the same panel (one pooled model);
 *  - nested: one model per country (Algeria, Denmark, Italy).
 *
 * SHAP and Relationships are views of the Explain tab; the rest is Model Details.
 *
 * Selecting a country must give:
 *  - a SHAP waterfall that can be read at phone width (every bar labelled, no
 *    label on top of another, value text at chart size) in both themes;
 *  - the Influence / Curves / Rules view, for all three kinds of run;
 *  - Relationships curves computed for that country, saying when the model is
 *    the global or the pooled one;
 *  - a name for a global fit that differs from a pooled fit, and a reason for
 *    the missing train scores of a pooled model's country.
 */

type Kind = 'global' | 'panel' | 'nested';

const COUNTRIES: Record<Kind, string[]> = {
  global: ['Algeria', 'Denmark'],
  panel: ['Algeria', 'Denmark'],
  nested: ['Algeria', 'Denmark', 'Italy'],
};
const MODELS = [
  { name: 'Linear Regression', model_type: 'linear_reg', engine: 'sklearn', params: {} },
  { name: 'Decision Tree', model_type: 'decision_tree', engine: 'sklearn', params: { tree_depth: 3 } },
];
const LIN = 'formula_1_linear_reg';
const TREE = 'formula_1_decision_tree';
/** Model ids as each run's rows carry them. */
const ids = (kind: Kind) =>
  kind === 'nested'
    ? { lin: `${LIN} | linear_reg`, tree: `${TREE} | decision_tree` }
    : { lin: LIN, tree: TREE };

const jobs: Record<Kind, string> = { global: '', panel: '', nested: '' };

async function runJob(request: APIRequestContext, kind: Kind): Promise<string> {
  const upload = await request.post('/api/data/upload', {
    multipart: {
      file: {
        name: `refinery_groups_${kind}.csv`,
        mimeType: 'text/csv',
        buffer: refineryCsv(COUNTRIES[kind], false),
      },
    },
  });
  expect(upload.ok(), await upload.text()).toBeTruthy();
  const { file_id: fileId } = await upload.json();
  const start = () =>
    request.post('/api/workflow/run', {
      data: {
        data_file_id: fileId,
        column_roles: { target: 'refinery_kbd', date: 'date', group: 'country', predictors: PREDICTORS },
        split_config: { type: 'initial_time_split', prop: 0.8 },
        recipes: [{ name: 'base', formula: FORMULA, steps: [] }],
        models: MODELS,
        workflow_set: {
          mode: 'cross',
          fit_mode: kind === 'panel' ? 'standard' : kind,
          per_group_prep: true,
        },
        tuning: { method: 'none' },
        cv: { type: 'vfold_cv', v: 2, enabled: false },
        metrics: { primary: 'rmse', all: ['rmse', 'mae', 'rsq'] },
        execution: { n_jobs: 1, generate_shap: true, random_seed: 1 },
      },
    });
  // The run route allows 10 starts a minute; wait out a full window if other
  // specs have just used it.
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

test.beforeAll(async ({ playwright }, testInfo) => {
  test.setTimeout(600_000);
  const request = await playwright.request.newContext({ baseURL: testInfo.project.use.baseURL });
  for (const kind of ['global', 'panel', 'nested'] as const) {
    jobs[kind] = await runJob(request, kind);
  }
  await request.dispose();
});

interface OpenOptions {
  theme?: 'dark' | 'light';
  viewport?: { width: number; height: number };
  /** The dashboard tab to open: Model Details (default) or Explain. */
  tab?: 'details' | 'explain';
}

/**
 * Model Details on one run in its own browser context (a page keeps the first
 * run it was opened on), with `option` selected.
 */
async function open(
  browser: Browser,
  testInfo: TestInfo,
  kind: Kind,
  option: string | null,
  { theme = 'dark', viewport = { width: 1440, height: 900 }, tab = 'details' }: OpenOptions = {},
): Promise<{ page: Page; context: BrowserContext }> {
  const context = await browser.newContext({ baseURL: testInfo.project.use.baseURL, viewport });
  const page = await context.newPage();
  await page.addInitScript((t) => {
    localStorage.setItem(
      'theme-storage',
      JSON.stringify({ state: { theme: t, presetId: t, presetLocked: false }, version: 1 }),
    );
  }, theme);
  if (tab === 'explain') await openExplain(page, jobs[kind]);
  else await openModelDetails(page, jobs[kind]);
  if (option) await modelSelect(page).selectOption(option);
  return { page, context };
}

/** What the SHAP waterfall shows: row labels, their overlaps, and value text size. */
async function measureWaterfall(page: Page) {
  return page.evaluate(() => {
    type Pt = { x: number; y: number };
    const heading = [...document.querySelectorAll('span')].find((s) => s.textContent === 'SHAP Waterfall');
    const gd = heading?.closest('div[class*="shadow-"]')?.querySelector('.js-plotly-plot') as
      | (HTMLElement & {
          data: Array<{ orientation?: string; x: unknown[]; y: unknown[] }>;
          _fullLayout: { _size: { w: number } };
        })
      | null;
    if (!gd?.data?.length) return null;
    const svg = gd.querySelector('svg.main-svg')!.getBoundingClientRect();
    const horizontal = gd.data[0].orientation === 'h';
    const rows = (horizontal ? gd.data[0].y : gd.data[0].x).length;

    // Corners of a text element on screen, following its rotation.
    const corners = (el: SVGGraphicsElement): Pt[] => {
      const box = el.getBBox();
      const m = el.getScreenCTM()!;
      return [
        [box.x, box.y],
        [box.x + box.width, box.y],
        [box.x + box.width, box.y + box.height],
        [box.x, box.y + box.height],
      ].map(([x, y]) => ({ x: m.a * x + m.c * y + m.e, y: m.b * x + m.d * y + m.f }));
    };
    // Separating-axis test with 1px tolerance.
    const overlap = (p: Pt[], q: Pt[]): boolean => {
      for (const poly of [p, q]) {
        for (let i = 0; i < 4; i += 1) {
          const a = poly[i];
          const b = poly[(i + 1) % 4];
          const nx = b.y - a.y;
          const ny = a.x - b.x;
          const len = Math.hypot(nx, ny) || 1;
          const proj = (pts: Pt[]) => pts.map((pt) => (pt.x * nx + pt.y * ny) / len);
          const pp = proj(p);
          const qq = proj(q);
          if (Math.min(...pp) >= Math.max(...qq) - 1 || Math.min(...qq) >= Math.max(...pp) - 1) return false;
        }
      }
      return true;
    };

    const ticks = horizontal ? [] : ([...gd.querySelectorAll('.xtick text')] as SVGGraphicsElement[]);
    const notes = [...gd.querySelectorAll('.annotation text.annotation-text')] as SVGGraphicsElement[];
    const labels = [...ticks, ...notes].map((el) => ({
      text: el.textContent ?? '',
      rect: el.getBoundingClientRect(),
      poly: corners(el),
      font: parseFloat(getComputedStyle(el).fontSize),
    }));
    const overlapping: string[] = [];
    for (let i = 0; i < labels.length; i += 1) {
      for (let j = i + 1; j < labels.length; j += 1) {
        if (overlap(labels[i].poly, labels[j].poly)) overlapping.push(`${labels[i].text} / ${labels[j].text}`);
      }
    }
    const outside = labels
      .filter(
        (l) =>
          l.rect.left < svg.left - 0.5 ||
          l.rect.right > svg.right + 0.5 ||
          l.rect.top < svg.top - 0.5 ||
          l.rect.bottom > svg.bottom + 0.5,
      )
      .map((l) => l.text);
    // Value text: the bar text of the vertical layout, the value line of the horizontal one.
    const valueHeights = horizontal
      ? labels.map((l) => l.font)
      : [...gd.querySelectorAll('.bars .point text, text.bartext')].map((t) => t.getBoundingClientRect().height);
    const scroller = document.scrollingElement!;
    return {
      orientation: horizontal ? 'h' : 'v',
      plotAreaWidth: Math.round(gd._fullLayout._size.w),
      rows,
      // One tick label per bar, or (horizontal) a label line and a value line per bar.
      rowsWithLabel: horizontal ? notes.length / 2 : ticks.length,
      minLabelFont: Math.min(...labels.map((l) => l.font)),
      overlapping,
      outside,
      minValueTextHeight: valueHeights.length ? Math.min(...valueHeights) : 0,
      pageOverflowX: scroller.scrollWidth - scroller.clientWidth,
    };
  });
}

test.describe('Model Details for one group of a grouped run', () => {
  test('the SHAP waterfall is readable at phone and desktop width in both themes', async ({
    browser,
    request,
  }, testInfo) => {
    test.setTimeout(600_000);
    const probe = await request.post('/api/interpret/shap/observations', {
      data: { workflow_id: jobs.global, model_id: LIN, group: 'Denmark' },
    });
    if (probe.status() === 404) {
      const detail = String((await probe.json()).detail ?? '');
      test.skip(/shap package is not installed/i.test(detail), detail);
    }
    expect(probe.ok(), await probe.text()).toBeTruthy();

    const selections: Array<{ kind: Kind; option: string; rows: number }> = [
      // Base + 4 predictors + the country dummy + prediction.
      { kind: 'global', option: `${LIN}::Denmark`, rows: 7 },
      { kind: 'nested', option: `${ids('nested').lin}::Italy`, rows: 6 },
    ];
    for (const theme of ['dark', 'light'] as const) {
      for (const viewport of [
        { width: 390, height: 844 },
        { width: 1440, height: 900 },
      ]) {
        for (const sel of selections) {
          const where = `${sel.kind} ${theme} ${viewport.width}px`;
          const { page, context } = await open(browser, testInfo, sel.kind, sel.option, {
            theme,
            viewport,
            tab: 'explain',
          });
          await page.getByRole('button', { name: 'SHAP', exact: true }).click();
          const card = cardTitled(page, 'SHAP Waterfall');
          await expect(card.locator('.js-plotly-plot .xtick text').first()).toBeAttached({ timeout: 90_000 });
          await card.scrollIntoViewIfNeeded();
          const narrow = viewport.width < 600;
          await expect
            .poll(async () => (await measureWaterfall(page))?.orientation, { timeout: 30_000 })
            .toBe(narrow ? 'h' : 'v');
          const m = (await measureWaterfall(page))!;

          expect(m.rows, `${where}: bars`).toBe(sel.rows);
          expect(m.rowsWithLabel, `${where}: bars with a label`).toBe(sel.rows);
          expect(m.overlapping, `${where}: labels on top of each other`).toEqual([]);
          expect(m.outside, `${where}: labels outside the chart`).toEqual([]);
          expect(m.minLabelFont, `${where}: label text size`).toBeGreaterThanOrEqual(12);
          expect(m.minValueTextHeight, `${where}: value text size`).toBeGreaterThanOrEqual(12);
          expect(m.pageOverflowX, `${where}: horizontal page scroll`).toBeLessThanOrEqual(0);
          // Phone width: the bars use the card's width (labels sit above them).
          if (narrow) expect(m.plotAreaWidth, `${where}: plot area width`).toBeGreaterThanOrEqual(180);
          await context.close();
        }
      }
    }
  });

  test('Influence / Curves / Rules serves a group of a global, a pooled and a nested fit', async ({
    browser,
    request,
  }, testInfo) => {
    test.setTimeout(600_000);
    const cases: Array<{ kind: Kind; group: string; scope: RegExp | null }> = [
      { kind: 'global', group: 'Denmark', scope: /^global · all groupsDenmark has no model of its own/ },
      { kind: 'panel', group: 'Denmark', scope: /^pooled · all groupsDenmark has no model of its own/ },
      { kind: 'nested', group: 'Italy', scope: null },
    ];
    for (const { kind, group, scope } of cases) {
      const { lin, tree } = ids(kind);
      const influence = async (groupVal: string | null) => {
        const response = await request.post('/api/diagnostics/influence', {
          data: { workflow_id: jobs[kind], model_id: lin, group_val: groupVal },
        });
        expect(response.ok(), `${kind} ${groupVal}: ${await response.text()}`).toBeTruthy();
        return (await response.json()) as { n: number; n_flagged: number; pooled: boolean };
      };
      const own = await influence(group);

      const { page, context } = await open(browser, testInfo, kind, `${lin}::${group}`);
      await page.getByRole('button', { name: 'Influence / Curves / Rules', exact: true }).click();
      const panel = page.getByTestId('model-diagnostics-panel');
      await expect(panel, `${kind}: diagnostics panel`).toBeVisible({ timeout: 90_000 });
      await expect(page.getByText(/cannot be selected/)).toHaveCount(0);

      // Linear model: Influence on the group's own training rows.
      await expect(panel.getByRole('tab')).toHaveText(['Influence', 'Curves', 'Importance']);
      await expect(
        panel.getByText(`${own.n_flagged} of ${own.n} training rows flagged as influential or outlying.`),
      ).toBeVisible({ timeout: 60_000 });
      if (scope) {
        // One model for every group: the group's rows are a part of its rows.
        const whole = await influence(null);
        const parts = await Promise.all(COUNTRIES[kind].map((g) => influence(g)));
        expect(own.pooled).toBe(true);
        expect(own.n).toBeLessThan(whole.n);
        expect(parts.reduce((sum, p) => sum + p.n, 0)).toBe(whole.n);
        expect(parts.reduce((sum, p) => sum + p.n_flagged, 0)).toBe(whole.n_flagged);
        await expect(panel.getByTestId('diagnostics-scope')).toHaveText(scope);
        await expect(panel.getByTestId('diagnostics-rows-scope')).toContainText(`${group}'s training rows`);
      } else {
        expect(own.pooled).toBe(false);
        await expect(panel.getByTestId('diagnostics-scope')).toHaveCount(0);
      }

      await panel.getByRole('tab', { name: 'Curves', exact: true }).click();
      await expect(panel.getByTestId('curve-rec').locator('.js-plotly-plot')).toBeVisible({ timeout: 60_000 });
      await panel.getByRole('tab', { name: 'Importance', exact: true }).click();
      await expect(panel.locator('.js-plotly-plot .gtitle')).toHaveText('Permutation importance (original)', {
        timeout: 90_000,
      });
      await expect(panel.getByRole('alert')).toHaveCount(0);

      // Tree model: Rules.
      await modelSelect(page).selectOption(`${tree}::${group}`);
      await expect(panel.getByRole('tab')).toHaveText(['Curves', 'Rules', 'Importance'], { timeout: 60_000 });
      await panel.getByRole('tab', { name: 'Rules', exact: true }).click();
      await expect(panel.getByRole('table', { name: 'Leaf rules' })).toBeVisible({ timeout: 60_000 });
      await expect(panel.getByText(/model's rules: they are the same for every group/)).toHaveCount(scope ? 1 : 0);
      await expect(panel.getByRole('alert')).toHaveCount(0);
      await context.close();
    }
  });

  test('Relationships curves are computed for the selected group and name a pooled or global model', async ({
    browser,
    request,
  }, testInfo) => {
    test.setTimeout(600_000);
    const pdp = async (kind: Kind, modelId: string, group: string | null, plotType: string) => {
      const params = new URLSearchParams({ variable: 'brent', plot_type: plotType });
      if (plotType === 'ICE') params.set('include_ice', 'true');
      if (group) params.set('group', group);
      const response = await request.get(
        `/api/results/${jobs[kind]}/pdp/${encodeURIComponent(modelId)}?${params.toString()}`,
      );
      expect(response.ok(), await response.text()).toBeTruthy();
      return (await response.json()) as { y_values: number[]; ice_lines?: number[][]; approximation: boolean };
    };
    /** y values of every curve of the relationship chart (the rug of observed values is not a curve). */
    const chartSeries = (page: Page) =>
      page.evaluate(() => {
        const plots = [...document.querySelectorAll('.js-plotly-plot')] as Array<
          HTMLElement & { data?: Array<{ y?: number[]; yaxis?: string }> }
        >;
        const gd = plots[plots.length - 1];
        return (gd?.data ?? []).filter((t) => t.yaxis !== 'y2').map((t) => (t.y ?? []).map(Number));
      });
    /** Number of rug traces (observed feature values) under the relationship chart. */
    const rugCount = (page: Page) =>
      page.evaluate(() => {
        const plots = [...document.querySelectorAll('.js-plotly-plot')] as Array<
          HTMLElement & { data?: Array<{ yaxis?: string }> }
        >;
        return (plots[plots.length - 1]?.data ?? []).filter((t) => t.yaxis === 'y2').length;
      });
    const generate = async (page: Page, plotType: 'PDP' | 'ICE' | 'ALE') => {
      await page.getByText('Plot Type', { exact: true }).locator('xpath=..').locator('select').selectOption(plotType);
      await page.getByRole('button', { name: 'Generate', exact: true }).click();
      await expect(page.getByTestId('relationship-scope')).toBeVisible({ timeout: 90_000 });
    };
    const close = (a: number[], b: number[]) =>
      a.length === b.length && a.every((v, i) => Math.abs(v - b[i]) <= 1e-6 * Math.max(1, Math.abs(b[i])));

    // Global fit: Denmark's curve is the global model on Denmark's test rows.
    const { lin } = ids('global');
    const denmark = await pdp('global', lin, 'Denmark', 'ICE');
    const algeria = await pdp('global', lin, 'Algeria', 'ICE');
    expect(close(denmark.y_values, algeria.y_values)).toBe(false);
    let opened = await open(browser, testInfo, 'global', `${lin}::Denmark`, { tab: 'explain' });
    let page = opened.page;
    await page.getByRole('button', { name: 'Relationships', exact: true }).click();
    await generate(page, 'ICE');
    await expect(page.getByTestId('relationship-scope')).toHaveText(
      "global · all groupsDenmark has no model of its own: this curve is the global model fitted on all groups, evaluated on Denmark's test rows.",
    );
    let series = await chartSeries(page);
    expect(series.some((y) => close(y, denmark.y_values)), "the mean line is Denmark's").toBe(true);
    expect(series.some((y) => close(y, algeria.y_values))).toBe(false);
    expect(series.length).toBe(denmark.ice_lines!.length + 1);
    // A model-computed curve carries the observed values of its rows as a rug.
    expect(await rugCount(page)).toBe(1);

    // Another group: the previous group's curve is not left on screen.
    await modelSelect(page).selectOption(`${lin}::Algeria`);
    await expect(page.getByText('Select a feature and plot type, then click Generate.')).toBeVisible();
    await expect(page.getByTestId('relationship-scope')).toHaveCount(0);
    await generate(page, 'PDP');
    await expect(page.getByTestId('relationship-scope')).toContainText("evaluated on Algeria's test rows");
    series = await chartSeries(page);
    expect(series.some((y) => close(y, algeria.y_values))).toBe(true);

    // The all-groups entry of the global fit says it is every group's rows.
    await modelSelect(page).selectOption(lin);
    await generate(page, 'PDP');
    await expect(page.getByTestId('relationship-scope')).toHaveText(
      'global · all groupsThis curve is the global model fitted on all groups, evaluated on the test rows of every group.',
    );
    await opened.context.close();

    // Standard fit on panel data: the pooled model on Denmark's test rows.
    const pooledDenmark = await pdp('panel', LIN, 'Denmark', 'PDP');
    opened = await open(browser, testInfo, 'panel', `${LIN}::Denmark`, { tab: 'explain' });
    page = opened.page;
    await page.getByRole('button', { name: 'Relationships', exact: true }).click();
    await generate(page, 'PDP');
    await expect(page.getByTestId('relationship-scope')).toHaveText(
      "pooled · all groupsDenmark has no model of its own: this curve is the pooled model fitted on all groups, evaluated on Denmark's test rows.",
    );
    series = await chartSeries(page);
    expect(series.some((y) => close(y, pooledDenmark.y_values))).toBe(true);
    await opened.context.close();

    // Nested fit: Italy's own model, with real ICE lines.
    const nested = ids('nested');
    const italy = await pdp('nested', nested.lin, 'Italy', 'ICE');
    expect(italy.approximation).toBe(false);
    opened = await open(browser, testInfo, 'nested', `${nested.lin}::Italy`, { tab: 'explain' });
    page = opened.page;
    await page.getByRole('button', { name: 'Relationships', exact: true }).click();
    await generate(page, 'ICE');
    await expect(page.getByTestId('relationship-scope')).toHaveText(
      "Italy's own model, evaluated on Italy's test rows.",
    );
    await expect(page.getByText(/Approximate ICE/)).toHaveCount(0);
    await expect(page.getByText('No ICE data available')).toHaveCount(0);
    series = await chartSeries(page);
    expect(series.some((y) => close(y, italy.y_values))).toBe(true);
    expect(series.length).toBe(italy.ice_lines!.length + 1);

    // A tree of the nested run resolves too (it has no coefficient line to fall back on).
    await modelSelect(page).selectOption(`${nested.tree}::Italy`);
    await generate(page, 'PDP');
    await expect(page.getByText(/Cannot compute partial dependence/)).toHaveCount(0);
    await opened.context.close();
  });

  test('a global fit is named apart from a pooled fit, and a pooled group says why it has no train scores', async ({
    browser,
  }, testInfo) => {
    test.setTimeout(300_000);
    const optionLabels = (page: Page) =>
      modelSelect(page)
        .locator('option')
        .evaluateAll((opts) => opts.map((o) => o.textContent));
    const fitRow = (page: Page) => cardTitled(page, 'Model Information').getByTestId('model-fit-kind');
    const metrics = (page: Page) => cardTitled(page, 'Performance Metrics');

    let opened = await open(browser, testInfo, 'global', `${LIN}::Denmark`);
    let page = opened.page;
    expect(await optionLabels(page)).toContain(`${LIN} (global · all groups)`);
    expect((await optionLabels(page)).some((l) => l?.includes('pooled'))).toBe(false);
    await expect(fitRow(page)).toHaveText('Fitglobal · one model for all groups');
    // A global fit records its training rows per group: train scores are shown.
    await expect(metrics(page).getByText('Train: —')).toHaveCount(0);
    await expect(page.getByTestId('pooled-train-note')).toHaveCount(0);
    await opened.context.close();

    opened = await open(browser, testInfo, 'panel', `${LIN}::Denmark`);
    page = opened.page;
    expect(await optionLabels(page)).toContain(`${LIN} (pooled · all groups)`);
    expect((await optionLabels(page)).some((l) => l?.includes('global ·'))).toBe(false);
    await expect(fitRow(page)).toHaveText('Fitpooled · one model for all groups');
    await expect(metrics(page).getByText('Train: —').first()).toBeVisible();
    await expect(page.getByTestId('pooled-train-note')).toHaveText(
      "No train scores for Denmark: one model was fitted on all groups, and this run records that model's training rows as one series, not per group. The scores shown are Denmark's own holdout rows.",
    );
    await page.getByRole('button', { name: 'Forecast vs Actuals', exact: true }).click();
    await expect(page.getByTestId('pooled-holdout-rows-note')).toContainText("Only Denmark's holdout rows are drawn");
    // The pooled entry itself has its training rows and no note.
    await modelSelect(page).selectOption(LIN);
    await expect(page.getByTestId('pooled-train-note')).toHaveCount(0);
    await expect(page.getByTestId('pooled-holdout-rows-note')).toHaveCount(0);
    await opened.context.close();

    opened = await open(browser, testInfo, 'nested', `${ids('nested').lin}::Italy`);
    page = opened.page;
    await expect(fitRow(page)).toHaveText('Fitnested · one model per group');
    await expect(page.getByTestId('pooled-train-note')).toHaveCount(0);
    await opened.context.close();
  });
});
