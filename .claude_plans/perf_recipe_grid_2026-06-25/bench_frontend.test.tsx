/**
 * FRONTEND PERFORMANCE BASELINE HARNESS (read-only; measures, does not optimize).
 *
 * Establishes a real, deterministic baseline for the render hot-paths flagged in
 * the dashboard's "hundreds of model results" scenario:
 *
 *   1. ModelSummaryTable — plain <table> with NO virtualization; pagination via
 *      Array.slice(); a FULL client-side re-sort of every filtered row runs in a
 *      useMemo keyed on [filteredStats, sort, visibleColumns] on every sort change
 *      (ModelSummaryTable.tsx:607-653). We mount it with ~300 real-typed
 *      RankedModel rows and time (a) initial mount and (b) a sort-triggered
 *      re-sort + repaint (clicking a column header flips sort state).
 *
 *   2. ForecastActualsChart — builds N+2 Plotly traces (1 actual line + 1 actual
 *      "shadow" glow + 1 fitted line per model) in a useMemo with no trace
 *      culling (ForecastActualsChart.tsx:78-148). We render it for ~100 models
 *      and capture the REAL traces array the component produced (SafePlot is
 *      mocked to capture its `data` prop) to record traces.length.
 *
 * Run:
 *   cd react-dashboard/frontend && \
 *     npx vitest run ../../.claude_plans/perf_recipe_grid_2026-06-25/bench_frontend.test.tsx
 *
 * Notes on measurement validity: jsdom has no layout/paint engine, so wall-clock
 * numbers here are a LOWER BOUND on real-browser cost (they capture JS work:
 * React reconciliation + the sort/useMemo + cell construction, but not actual
 * style/layout/paint). They are still a useful, deterministic regression anchor
 * for the JS portion of the hot path, and the trace COUNT is exact.
 */
import { describe, it, expect, vi } from 'vitest';
import { render, screen, fireEvent, cleanup } from '@testing-library/react';
import type { RankedModel, OutputRow } from '../../react-dashboard/frontend/src/types/modelResults';

// ---------------------------------------------------------------------------
// Mock SafePlot so we capture the REAL traces the chart's useMemo produced,
// without paying for Plotly's WebGL/layout work in jsdom. We assert on the
// `data` prop the canonical ForecastActualsChart passes in.
// ---------------------------------------------------------------------------
const capturedPlotData: { current: unknown[] | null } = { current: null };
vi.mock('../../react-dashboard/frontend/src/components/charts/SafePlot', () => ({
  SafePlot: (props: { data?: unknown[] }) => {
    capturedPlotData.current = props.data ?? [];
    return null;
  },
  default: (props: { data?: unknown[] }) => {
    capturedPlotData.current = props.data ?? [];
    return null;
  },
}));

import { ModelSummaryTable } from '../../react-dashboard/frontend/src/features/dashboard/model-comparison/ModelSummaryTable';
import { ForecastActualsChart } from '../../react-dashboard/frontend/src/components/charts/ForecastActualsChart';

// ---------------------------------------------------------------------------
// Synthetic, real-typed data builders. Values are plausible (no NaN/Inf) so the
// gradient/delta/sort code all run the same branches a real run would.
// ---------------------------------------------------------------------------
function makeModelStats(n: number): RankedModel[] {
  const rows: RankedModel[] = [];
  for (let i = 0; i < n; i++) {
    const rmse = 0.5 + ((i * 37) % 100) / 50; // deterministic spread, no ties-only
    rows.push({
      // Unique per row (a real comparison table has one row per fitted model);
      // duplicate ids would let React dedupe rows and understate the cost.
      model_id: `wf_${i}_${['linear_reg', 'boost_tree', 'rand_forest', 'arima_reg'][i % 4]} | engine_${i % 4}`,
      model: ['linear_reg', 'boost_tree', 'rand_forest', 'arima_reg'][i % 4],
      wflow_id: `Recipe ${i % 12}`,
      engine: ['sklearn', 'xgboost', 'lightgbm', 'statsmodels'][i % 4],
      formula: 'y ~ x1 + x2 + x3 + lag_1 + lag_7 + roll_mean_7',
      train_rmse: rmse * 0.8,
      train_mae: rmse * 0.6,
      train_smape: 5 + (i % 30),
      train_rsq: 0.6 + ((i % 30) / 100),
      train_mda: 0.5 + ((i % 40) / 100),
      test_rmse: rmse,
      test_mae: rmse * 0.75,
      test_mape: 8 + (i % 25),
      test_smape: 6 + (i % 28),
      test_rsq: 0.4 + ((i % 50) / 100),
      test_mda: 0.5 + ((i % 35) / 100),
      cv_rmse: rmse * 1.05,
      cv_rsq: 0.4 + ((i % 45) / 100),
      cv_mae: rmse * 0.78,
      cv_smape: 6.5 + (i % 27),
      durbin_watson: 1.5 + ((i % 10) / 10),
      ljung_box_pvalue: ((i % 100) / 100),
      shapiro_wilk_p: ((i % 90) / 100),
      adj_rsq: 0.38 + ((i % 50) / 100),
      rse: rmse * 0.9,
      max_p_value: ((i % 20) / 100),
      max_vif: 1 + (i % 8),
      n_params: 6 + (i % 5),
      n_obs_train: 200,
      n_obs_test: 50,
      rank: i + 1,
      rank_score: 1 - i / n,
    });
  }
  return rows;
}

function makeOutputs(nModels: number, perSeries: number): OutputRow[] {
  const rows: OutputRow[] = [];
  const base = Date.UTC(2020, 0, 1);
  for (let m = 0; m < nModels; m++) {
    const modelId = `wf_${m} | model_${m}`;
    for (let t = 0; t < perSeries; t++) {
      const split: OutputRow['split'] = t < perSeries * 0.7 ? 'train' : 'test';
      const actual = 100 + Math.sin(t / 6) * 10 + m * 0.1;
      rows.push({
        date: new Date(base + t * 86400000).toISOString(),
        actuals: actual,
        fitted: actual + ((m + t) % 5) - 2,
        residuals: ((m + t) % 5) - 2,
        model_id: modelId,
        model: `model_${m}`,
        wflow_id: `wf_${m}`,
        split,
      });
    }
  }
  return rows;
}

// Median of a small sample to damp JIT/GC jitter.
function median(xs: number[]): number {
  const s = [...xs].sort((a, b) => a - b);
  const mid = Math.floor(s.length / 2);
  return s.length % 2 ? s[mid] : (s[mid - 1] + s[mid]) / 2;
}

const N_MODELS_TABLE = 300;
const N_MODELS_CHART = 100;

describe('ModelSummaryTable render-path baseline (no virtualization)', () => {
  it('mounts ~300 rows and times a sort-triggered re-sort + repaint', () => {
    const stats = makeModelStats(N_MODELS_TABLE);
    const noop = () => {};

    // --- (a) initial mount ---
    const mountTimes: number[] = [];
    let lastRender: ReturnType<typeof render> | null = null;
    for (let r = 0; r < 3; r++) {
      const t0 = performance.now();
      lastRender = render(
        <ModelSummaryTable
          modelStats={stats}
          showTrainMetrics={true}
          showFormula={true}
          showDiagnostics={true}
          showCVMetrics={true}
          selectedModels={[]}
          onSelectModel={noop}
          isDark={true}
          searchQuery=""
        />
      );
      mountTimes.push(performance.now() - t0);
      if (r < 2) {
        cleanup();
        lastRender = null;
      }
    }
    const mountMs = median(mountTimes);

    // Header reads "300 total" — confirms all rows entered the filtered/sorted
    // path (only `pageSize` of them are in the DOM thanks to slice() pagination).
    expect(screen.getByText(`${N_MODELS_TABLE} total`)).toBeTruthy();

    // --- (b) sort-triggered re-sort: click a sortable metric header. This flips
    // `sort` state, invalidating the sortedStats useMemo (a full re-sort over all
    // 300 filtered rows) and re-rendering the page. We time clicks across several
    // columns and take the median.
    const sortTimes: number[] = [];
    const headerLabels = ['Test RMSE', 'Test R²', 'Train MAE', 'Max P', 'CV RMSE', 'Test MAE'];
    for (const label of headerLabels) {
      const matches = screen.queryAllByTitle(`Sort by ${label}`);
      if (matches.length === 0) continue;
      const t0 = performance.now();
      fireEvent.click(matches[0]);
      sortTimes.push(performance.now() - t0);
    }
    const sortMs = sortTimes.length > 0 ? median(sortTimes) : NaN;

    cleanup();

    // eslint-disable-next-line no-console
    console.log(
      `\n[BENCH] ModelSummaryTable rows=${N_MODELS_TABLE} ` +
        `mount_median_ms=${mountMs.toFixed(2)} ` +
        `sort_repaint_median_ms=${Number.isNaN(sortMs) ? 'n/a' : sortMs.toFixed(2)} ` +
        `(samples mount=${mountTimes.length} sort=${sortTimes.length})\n`
    );

    expect(mountMs).toBeGreaterThan(0);
    expect(sortTimes.length).toBeGreaterThan(0);
  });
});

describe('ForecastActualsChart trace-count baseline (no trace culling)', () => {
  it('builds N+2 traces for ~100 models', () => {
    const outputs = makeOutputs(N_MODELS_CHART, 60);

    const t0 = performance.now();
    render(<ForecastActualsChart outputs={outputs} isDark={true} height={500} />);
    const buildMs = performance.now() - t0;

    const traces = capturedPlotData.current ?? [];
    const traceCount = traces.length;

    cleanup();

    // eslint-disable-next-line no-console
    console.log(
      `\n[BENCH] ForecastActualsChart models=${N_MODELS_CHART} ` +
        `traces=${traceCount} (expected N+2=${N_MODELS_CHART + 2}) ` +
        `build+render_ms=${buildMs.toFixed(2)}\n`
    );

    // N fitted lines + 1 Actual + 1 _actual_shadow == N+2. This is the documented
    // bottleneck: every model adds a trace, none are culled.
    expect(traceCount).toBe(N_MODELS_CHART + 2);
  });
});
