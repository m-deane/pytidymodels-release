/**
 * AsofWorkflowPanel — candidate backtests, selection, signal strength and a costed trade
 * simulation on a planted and a null forward curve, side by side. Runs as one backend job.
 * Trade parameters are assumptions: editable here and flagged as such.
 */
import { useEffect, useMemo, useState, type ReactNode } from 'react';
import { ChartEmptyState } from '../../components/charts/ChartEmptyState';
import {
  ASOF_TRADE_KEYS,
  getAsofOptions,
  startAsofRun,
  uploadSignalsTable,
  waitForAsofJob,
  type AsofOptions,
  type AsofTradeKey,
  type AsofVariantResult,
} from '../../api/signals';
import { useAsofRunStore } from '../../store/asofRunStore';
import { formatMetric } from '../../utils/numberFormat';
import { AsofCharts } from './SignalsCharts';

const fmt = (value: number | null | undefined, digits = 3): string =>
  value === null || value === undefined || !Number.isFinite(value) ? '—' : value.toFixed(digits);

/** p-value: three decimals, and `<0.001` below that instead of `0.000`. */
const fmtP = (value: number | null | undefined): string =>
  formatMetric(value, { metric: 'p_value', precision: 3, fallback: '—' });

/** The server reports the random-entry percentile as a 0-1 share; shown on the 0-100 scale. */
const fmtPercentile = (share: number | null | undefined): string =>
  share === null || share === undefined ? '—' : fmt(share * 100, 1);

/**
 * A result table in its own horizontal scroller, with space between columns.
 * Values do not wrap (headers may), so on a narrow screen the table scrolls instead of
 * running numbers together or past the panel edge.
 */
function ResultTable({ testId, compact = false, children }: { testId?: string; compact?: boolean; children: ReactNode }) {
  const gap = compact ? '[&_td]:pr-2.5 [&_th]:pr-2.5' : '[&_td]:pr-4 [&_th]:pr-4';
  return (
    <div className="overflow-x-auto">
      <table className={`w-full text-sm ${gap} [&_td]:whitespace-nowrap [&_th]:align-bottom`} data-testid={testId}>
        {children}
      </table>
    </div>
  );
}

const TRADE_LABELS: Record<AsofTradeKey, string> = {
  entry_threshold: 'Entry threshold (divergence)',
  cost_per_trade: 'Cost per trade',
  exit_fraction: 'Exit when divergence closed',
  stop_multiple: 'Stop (x entry divergence)',
  slippage_frac: 'Slippage (fraction of divergence)',
};

const inputClass = 'form-control form-hit mt-1 w-full rounded border border-[var(--border)] bg-transparent px-2 py-1';

export function AsofVariantView({ variant, data, jobId }: { variant: string; data: AsofVariantResult; jobId: string }) {
  const horizons = [1, 2, 3, 4, 5, 6];
  const label = (id: string) => data.candidates.find((c) => c.id === id)?.label ?? id;
  const err = (c: string, h: number) => data.error_by_horizon.find((r) => r.candidate === c && r.horizon === h);
  const dir = (c: string, h: number) => data.direction_by_horizon.find((r) => r.candidate === c && r.horizon === h);
  const ids = Array.from(new Set(data.error_by_horizon.map((r) => r.candidate)));
  const trade = data.trade;
  const sig = (slice: string) => data.signal_by_horizon.filter((r) => r.slice === slice);

  return (
    <div className="space-y-4" data-testid={`asof-variant-${variant}`}>
      <h3 className="text-base font-semibold capitalize">
        {variant} forward curve{' '}
        <span
          data-testid={`asof-detected-${variant}`}
          className={`ml-2 rounded px-2 py-0.5 text-xs ${data.signal_detected ? 'bg-emerald-500/20' : 'bg-zinc-500/20'}`}
        >
          {data.signal_detected ? 'signal detected (Holm p < 0.05)' : 'no Holm-significant horizon'}
        </span>
      </h3>
      <p className="text-xs text-[var(--text-muted)]">
        {data.groups.length} groups, {data.n_months} months, {data.n_asof_dates} as-of dates ({data.n_tuning_asof} tuning up
        to {data.tuning_cutoff}, {data.n_holdout_asof} holdout). Baseline variable: {data.baseline_variable}.
      </p>

      {Object.keys(data.candidate_errors).length > 0 && (
        <ul className="list-disc pl-5 text-sm text-amber-600" data-testid={`asof-candidate-errors-${variant}`}>
          {Object.entries(data.candidate_errors).map(([id, msg]) => (
            <li key={id}>{label(id)}: {msg}</li>
          ))}
        </ul>
      )}

      <div>
        <h4 className="mb-1 text-sm font-medium">Selection (tuning folds): Pareto, then desirability</h4>
        <ResultTable testId={`asof-selection-${variant}`}>
          <thead><tr className="text-left text-[var(--text-muted)]"><th>Candidate</th><th>Pareto rank</th><th>RMSE</th><th>Hit rate</th><th>Desirability</th><th>Beats baseline</th></tr></thead>
          <tbody>
            {data.selection.pareto.map((p) => {
              const d = data.selection.desirability.find((x) => x.wflow_id === p.wflow_id);
              const beats = data.selection.beats_baseline[p.wflow_id];
              return (
                <tr key={p.wflow_id} className={p.wflow_id === data.selection.chosen ? 'font-semibold' : ''}>
                  <td>{label(p.wflow_id)}{p.wflow_id === data.selection.chosen ? ' (chosen)' : ''}</td>
                  <td>{p.pareto_rank}</td><td>{fmt(p.rmse)}</td><td>{fmt(p.hit_rate)}</td>
                  <td>{fmt(d?.desirability)}</td>
                  <td>{beats === null || beats === undefined ? '—' : beats ? 'yes' : 'no'}</td>
                </tr>
              );
            })}
          </tbody>
        </ResultTable>
      </div>

      <div>
        <h4 className="mb-1 text-sm font-medium">RMSE by months ahead</h4>
        <ResultTable testId={`asof-error-table-${variant}`}>
          <thead><tr className="text-left text-[var(--text-muted)]"><th>Candidate</th>{horizons.map((h) => <th key={h}>M+{h}</th>)}</tr></thead>
          <tbody>
            {ids.map((c) => (
              <tr key={c}><td>{label(c)}</td>{horizons.map((h) => <td key={h}>{fmt(err(c, h)?.rmse, 2)}</td>)}</tr>
            ))}
          </tbody>
        </ResultTable>
      </div>

      <div>
        <h4 className="mb-1 text-sm font-medium">Direction hit rate: sign(fair - forward) vs sign(settlement - forward)</h4>
        {/* Six horizons have to fit half the panel, so the interval sits under its rate in small
            type, the cells are padded less and the candidate name may wrap. */}
        <ResultTable testId={`asof-direction-table-${variant}`} compact>
          <thead><tr className="text-left text-[var(--text-muted)]"><th>Candidate</th>{horizons.map((h) => <th key={h}>M+{h}</th>)}</tr></thead>
          <tbody>
            {ids.map((c) => (
              <tr key={c} className="align-top">
                <td className="!whitespace-normal">{label(c)}</td>
                {horizons.map((h) => {
                  const r = dir(c, h);
                  return (
                    <td key={h} title={r ? `n=${r.n}, as-of dates=${r.n_asof}` : ''}>
                      {r ? (
                        <>
                          {fmt(r.hit_rate, 2)}{' '}
                          <span className="block text-[11px] leading-4 text-[var(--text-muted)]">
                            [{fmt(r.ci_lower, 2)}, {fmt(r.ci_upper, 2)}]
                          </span>
                        </>
                      ) : '—'}
                    </td>
                  );
                })}
              </tr>
            ))}
          </tbody>
        </ResultTable>
        <p className="mt-1 text-xs text-[var(--text-muted)]">Hit rate, with its interval underneath.</p>
      </div>

      <div>
        <h4 className="mb-1 text-sm font-medium">Signal by entry horizon ({data.n_trials} horizons tested; Holm adjusted)</h4>
        <ResultTable testId={`asof-signal-table-${variant}`}>
          <thead><tr className="text-left text-[var(--text-muted)]"><th>Horizon</th><th>IC (tuning)</th><th>Holm p</th><th>Hit rate (tuning)</th><th>IC (holdout)</th><th>Hit rate (holdout)</th></tr></thead>
          <tbody>
            {sig('tuning').map((r) => {
              const h = sig('holdout').find((x) => x.horizon === r.horizon);
              return (
                <tr key={r.horizon}>
                  <td>M+{r.horizon}</td><td>{fmt(r.ic)}</td><td>{fmtP(r.p_holm)}</td>
                  <td>{fmt(r.hit_rate, 2)} [{fmt(r.ci_lower, 2)}, {fmt(r.ci_upper, 2)}]</td>
                  <td>{fmt(h?.ic)}</td><td>{fmt(h?.hit_rate, 2)}</td>
                </tr>
              );
            })}
          </tbody>
        </ResultTable>
        <p className="mt-1 text-xs text-[var(--text-muted)]">
          Entry horizon rule: {data.entry_rule}. Chosen: {data.entry_horizon === null ? 'none' : `M+${data.entry_horizon}`}.
        </p>
      </div>

      <div data-testid={`asof-trade-${variant}`}>
        <h4 className="mb-1 text-sm font-medium">Trade simulation</h4>
        {trade.status !== 'ok' ? (
          <ChartEmptyState message="No trades simulated" reason={trade.message} height={120} />
        ) : (
          <>
            <ResultTable>
              <thead><tr className="text-left text-[var(--text-muted)]"><th>Slice</th><th>Trades</th><th>Net PnL</th><th>Hit rate</th><th>Sharpe (monthly)</th><th>Max drawdown</th><th>Random-entry percentile</th></tr></thead>
              <tbody>
                {(['tuning', 'holdout'] as const).map((s) => {
                  const slice = trade[s]!;
                  return (
                    <tr key={s}>
                      <td>{s}</td><td>{slice.metrics.n_trades}</td><td>{fmt(slice.metrics.total_pnl, 2)}</td>
                      <td>{fmt(slice.metrics.hit_rate, 2)}</td><td>{fmt(slice.metrics.sharpe_monthly, 2)}</td>
                      <td>{fmt(slice.metrics.max_drawdown, 2)}</td><td>{fmtPercentile(slice.baseline?.percentile)}</td>
                    </tr>
                  );
                })}
              </tbody>
            </ResultTable>
            <p className="mt-1 text-xs" data-testid={`asof-gates-${variant}`}>
              Holdout net PnL positive: {trade.gates?.holdout_pnl_positive ? 'yes' : 'no'}; above random-entry 95th percentile:{' '}
              {trade.gates?.above_random_p95 ? 'yes' : 'no'}.
            </p>
            {trade.notes?.map((n) => <p key={n} className="text-xs text-amber-600">{n}</p>)}
          </>
        )}
      </div>

      <AsofCharts jobId={jobId} variant={variant} />
    </div>
  );
}

export function AsofWorkflowPanel() {
  const [options, setOptions] = useState<AsofOptions | null>(null);
  const [source, setSource] = useState<'generated' | 'upload'>('generated');
  const [strength, setStrength] = useState(1);
  const [seed, setSeed] = useState(42);
  const [nSamples, setNSamples] = useState(1800);
  const [minTrain, setMinTrain] = useState(18);
  const [trade, setTrade] = useState<Partial<Record<AsofTradeKey, string>>>({});
  const [fundFile, setFundFile] = useState<File | null>(null);
  const [curveFile, setCurveFile] = useState<File | null>(null);
  const [optionsError, setOptionsError] = useState<string | null>(null);
  const { jobId, result, stage, error: runError } = useAsofRunStore();
  const busy = stage !== null;
  const error = runError ?? optionsError;

  useEffect(() => {
    getAsofOptions().then(setOptions).catch((err: unknown) => setOptionsError(err instanceof Error ? err.message : String(err)));
  }, []);

  const defaults = useMemo(() => {
    const first = result ? Object.values(result.variants)[0] : null;
    return first?.trade.defaults ?? null;
  }, [result]);

  const generatorMissing = options !== null && !options.generator_available;
  const canRun = !busy && (source === 'generated' ? !generatorMissing : Boolean(fundFile && curveFile));

  // Writes go to the store, not to this component, so a job started here still
  // lands when the panel has been unmounted by a tab change.
  const run = async () => {
    const set = useAsofRunStore.setState;
    set({ stage: 'starting', error: null });
    try {
      const tradeParams: Partial<Record<AsofTradeKey, number>> = {};
      for (const key of ASOF_TRADE_KEYS) {
        const raw = trade[key];
        if (raw !== undefined && raw.trim() !== '' && Number.isFinite(Number(raw))) tradeParams[key] = Number(raw);
      }
      const request = {
        data_source: source,
        planted_strength: strength,
        seed,
        n_samples: nSamples,
        n_groups: 2,
        min_train_months: minTrain,
        variants: ['planted', 'null'],
        trade_params: tradeParams,
        ...(source === 'upload' && fundFile && curveFile
          ? {
              fundamentals_file_id: await uploadSignalsTable(fundFile),
              curve_file_id: await uploadSignalsTable(curveFile),
            }
          : {}),
      };
      const started = await startAsofRun(request);
      set({ result: null, jobId: null });
      const done = await waitForAsofJob(started.job_id, (next) => set({ stage: next }));
      set({ jobId: started.job_id, result: done });
    } catch (err) {
      set({ error: err instanceof Error ? err.message : String(err) });
    } finally {
      set({ stage: null });
    }
  };

  const variants = result ? Object.entries(result.variants) : [];

  return (
    <section className="space-y-4 rounded-lg border border-[var(--border)] p-4" data-testid="asof-panel">
      <h2 className="text-base font-semibold">As-of workflow: candidates, selection, signal and trades</h2>
      <p className="text-xs text-[var(--text-muted)]">
        Four candidates are backtested point in time on the first 75% of as-of dates (M+1 to M+6), selected by Pareto then
        desirability, then used for fair values, signal tests and a costed trade simulation. The last 25% is the holdout.
      </p>

      <div className="grid grid-cols-1 gap-4 md:grid-cols-4">
        <label className="block text-sm">
          Data
          <select value={source} onChange={(e) => setSource(e.target.value as typeof source)} data-testid="asof-source" className={inputClass}>
            <option value="generated">Generated (planted and null)</option>
            <option value="upload">Uploaded CSVs</option>
          </select>
        </label>
        {source === 'generated' ? (
          <>
            <label className="block text-sm">
              Planted strength
              <input type="number" step="0.25" min={0} value={strength} onChange={(e) => setStrength(Number(e.target.value))} data-testid="asof-strength" className={inputClass} />
            </label>
            <label className="block text-sm">
              Seed
              <input type="number" min={0} value={seed} onChange={(e) => setSeed(Number(e.target.value))} data-testid="asof-seed" className={inputClass} />
            </label>
            <label className="block text-sm">
              Daily rows per group
              <input type="number" min={900} max={3000} step={30} value={nSamples} onChange={(e) => setNSamples(Number(e.target.value))} data-testid="asof-samples" className={inputClass} />
            </label>
          </>
        ) : (
          <>
            <label className="block text-sm md:col-span-2">
              Fundamentals CSV (date, group, numeric drivers)
              <input type="file" accept=".csv" data-testid="asof-file-fundamentals" className="mt-1 block w-full text-xs" onChange={(e) => setFundFile(e.target.files?.[0] ?? null)} />
            </label>
            <label className="block text-sm">
              Curve CSV (observation_date, target_period, forward_price, settlement)
              <input type="file" accept=".csv" data-testid="asof-file-curve" className="mt-1 block w-full text-xs" onChange={(e) => setCurveFile(e.target.files?.[0] ?? null)} />
            </label>
          </>
        )}
        <label className="block text-sm">
          First training window (months)
          <input type="number" min={12} max={36} value={minTrain} onChange={(e) => setMinTrain(Number(e.target.value))} data-testid="asof-min-train" className={inputClass} />
        </label>
      </div>

      <fieldset className="rounded border border-amber-500/40 p-3" data-testid="asof-trade-params">
        <legend className="px-1 text-sm font-medium">Trade parameters (assumptions)</legend>
        <p className="mb-2 text-xs text-[var(--text-muted)]">
          Left blank, defaults are computed on the tuning slice (entry 1 std of divergence, cost 5% of settlement std, exit at 50% closed, stop at 2x). Editing
          a value and re-running scores the holdout again; the result says how often.
        </p>
        <div className="grid grid-cols-1 gap-3 md:grid-cols-5">
          {ASOF_TRADE_KEYS.map((key) => (
            <label key={key} className="block text-xs">
              {TRADE_LABELS[key]} <span className="rounded bg-amber-500/20 px-1">assumption</span>
              <input
                type="number"
                step="any"
                min={0}
                value={trade[key] ?? ''}
                placeholder={defaults ? fmt(defaults[key], 3) : 'auto'}
                onChange={(e) => setTrade((prev) => ({ ...prev, [key]: e.target.value }))}
                data-testid={`asof-trade-${key}`}
                className={inputClass}
              />
            </label>
          ))}
        </div>
      </fieldset>

      {generatorMissing && source === 'generated' && (
        <p role="alert" className="text-sm text-amber-600" data-testid="asof-generator-missing">
          The synthetic generator is not available in this deployment. Upload CSVs instead.
        </p>
      )}
      <button type="button" disabled={!canRun} onClick={run} data-testid="asof-run" className="shell-hit rounded bg-[var(--primary)] px-4 py-2 text-sm font-medium text-[var(--on-primary)] disabled:opacity-50">
        Run as-of workflow
      </button>
      {busy && <p role="status" data-testid="asof-status" className="text-sm">{stage ?? 'Running'}…</p>}
      {error && <p role="alert" className="text-sm text-red-500" data-testid="asof-error">{error}</p>}

      {!result ? (
        !busy && <ChartEmptyState message="No as-of results yet" reason="Run the workflow to fit the candidates and simulate trades." height={160} />
      ) : (
        <>
          {result.comparison.available && (
            <div
              role="note"
              data-testid="asof-comparison"
              className={`rounded-md border px-4 py-2 text-sm ${result.comparison.signal_survives_null ? 'border-emerald-500/40 bg-emerald-500/10' : 'border-amber-500/40 bg-amber-500/10'}`}
            >
              <strong>{result.comparison.signal_survives_null ? 'Signal survives the null check. ' : 'Signal does not clearly survive the null check. '}</strong>
              {result.comparison.verdict}
            </div>
          )}
          <div className="grid grid-cols-1 gap-6 xl:grid-cols-2">
            {variants.map(([name, data]) => (
              <AsofVariantView key={name} variant={name} data={data} jobId={jobId as string} />
            ))}
          </div>
          <details className="text-sm" data-testid="asof-assumptions">
            <summary className="cursor-pointer font-medium">Assumptions</summary>
            <ul className="mt-2 list-disc pl-5">
              {result.assumptions.map((a) => <li key={a}>{a}</li>)}
              {variants[0]?.[1].trade.assumptions?.map((a) => <li key={a}>{a}</li>)}
            </ul>
          </details>
        </>
      )}
    </section>
  );
}
