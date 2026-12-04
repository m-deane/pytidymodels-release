/**
 * SignalsTab — compare model fair values with the forward curve and test price
 * convergence to settlement. Flow: upload three tables → choose target and
 * drivers → run (a model is refit at every forecast date, point in time) →
 * read the signal, charts and fold-by-fold backtest.
 */
import { useEffect, useRef, useState } from 'react';
import { Download, Radio } from 'lucide-react';
import { ChartEmptyState } from '../../components/charts/ChartEmptyState';
import {
  SIGNAL_LABEL,
  downloadSignalsSample,
  getSignalsSamples,
  registerSignalsDataset,
  startSignalsBacktest,
  startSignalsRun,
  uploadSignalsTable,
  waitForSignalsJob,
  type SignalsBacktestResult,
  type SignalsDatasetResponse,
  type SignalsRunResult,
  type SignalsSampleTable,
  type SignalsSamples,
} from '../../api/signals';
import { generateSignalsScript, type SignalsScriptConfig } from '../../utils/codeGenerator';
import { MultiSelect } from '../../components/ui/MultiSelect';
import { useSignalsRunStore, type SignalsRanWith, type SignalsTableKey } from '../../store/signalsRunStore';
import { SignalsCharts } from './SignalsCharts';
import { AsofWorkflowPanel } from './AsofWorkflowPanel';

type TableKey = SignalsTableKey;
type RanWith = SignalsRanWith;

const TABLES: ReadonlyArray<{ key: TableKey; label: string; hint: string }> = [
  {
    key: 'fundamentals',
    label: 'Fundamentals',
    hint: 'as_of_date, date, variable, value, value_type, publication_date',
  },
  { key: 'forwards', label: 'Forward curves', hint: 'observation_date, target_period, forward_value' },
  { key: 'settlements', label: 'Settlements', hint: 'settlement_period, settlement_value' },
];

const TABLE_LABELS: Record<string, string> = Object.fromEntries(TABLES.map(({ key, label }) => [key, label]));
const PRODUCT_TYPE_LABELS: Record<string, string> = { outright: 'Outright', spread: 'Spread', margin: 'Margin' };

const MODEL_LABELS: Record<string, string> = {
  linear_reg: 'Linear regression',
  rand_forest: 'Random forest',
};
// Used until the server has described a dataset (and if it sends no model list).
const FALLBACK_MODELS = ['linear_reg', 'rand_forest'];


const fmt = (value: number | null | undefined, digits = 3): string =>
  value === null || value === undefined || !Number.isFinite(value) ? '—' : value.toFixed(digits);

/** A metric value, or the word `undefined` when the backend scored cohorts but the statistic cannot be computed. */
const fmtMetric = (value: number | null | undefined, defined: boolean | undefined): string =>
  defined === false ? 'undefined' : fmt(value);

/** True on touch-first devices. Read once; the pointer type does not change mid-session. */
function isCoarsePointer(): boolean {
  return typeof window !== 'undefined' && typeof window.matchMedia === 'function' && window.matchMedia('(pointer: coarse)').matches;
}

export function SignalsTab() {
  const [coarsePointer] = useState(isCoarsePointer);
  const files = useRef<Partial<Record<TableKey, File>>>({});
  const [fileNames, setFileNames] = useState<Partial<Record<TableKey, string>>>({});
  const [target, setTarget] = useState('');
  const [drivers, setDrivers] = useState('');
  const [productType, setProductType] = useState<'outright' | 'spread' | 'margin'>('outright');
  const [model, setModel] = useState('linear_reg');
  const [nDates, setNDates] = useState(24);
  const [pickedDates, setPickedDates] = useState<string[]>([]);
  const [nFolds, setNFolds] = useState(3);
  const [copyState, setCopyState] = useState<'idle' | 'copied' | 'fallback'>('idle');
  const [scriptText, setScriptText] = useState<string | null>(null);
  // The finished run is held in a store so it is still shown after leaving the tab and coming back.
  // ranWith: settings of the run on screen; the backtest must test that model, not later form edits.
  const { dataset, jobId, result, backtest, ranWith } = useSignalsRunStore();
  const setDataset = (value: SignalsDatasetResponse) => useSignalsRunStore.setState({ dataset: value });
  const setJobId = (value: string) => useSignalsRunStore.setState({ jobId: value });
  const setResult = (value: SignalsRunResult | null) => useSignalsRunStore.setState({ result: value });
  const setBacktest = (value: SignalsBacktestResult | null) => useSignalsRunStore.setState({ backtest: value });
  const setRanWith = (value: RanWith | null) => useSignalsRunStore.setState({ ranWith: value });
  const abort = useRef<AbortController | null>(null);
  const [busy, setBusy] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  // Leaving the tab cancels any job still being polled.
  useEffect(() => () => abort.current?.abort(), []);

  // Sample tables the server bundles. Without them the block is simply not shown.
  const [samples, setSamples] = useState<SignalsSamples | null>(null);
  const [sampleError, setSampleError] = useState<string | null>(null);
  useEffect(() => {
    let cancelled = false;
    getSignalsSamples()
      .then((value) => {
        if (!cancelled && Array.isArray(value?.tables) && value.tables.length > 0) setSamples(value);
      })
      .catch(() => {
        /* no sample tables on this server */
      });
    return () => {
      cancelled = true;
    };
  }, []);
  const downloadSample = async (table: SignalsSampleTable) => {
    setSampleError(null);
    try {
      await downloadSignalsSample(table);
    } catch {
      setSampleError('The sample table could not be downloaded. Try again in a moment.');
    }
  };

  const modelIds = dataset?.models?.length ? dataset.models : FALLBACK_MODELS;
  const chartKinds = dataset?.figure_kinds;
  const serverDates = dataset?.forecast_dates ?? [];

  const ready = TABLES.every(({ key }) => fileNames[key]) && target.trim() && drivers.trim();

  const guard = async (label: string, action: () => Promise<void>) => {
    setBusy(label);
    setError(null);
    try {
      await action();
    } catch (err) {
      if (!abort.current?.signal.aborted) setError(err instanceof Error ? err.message : String(err));
    } finally {
      if (!abort.current?.signal.aborted) setBusy(null);
    }
  };

  const run = () =>
    guard('Running signals…', async () => {
      abort.current = new AbortController();
      const { signal } = abort.current;
      const ids = {} as Record<TableKey, string>;
      for (const { key } of TABLES) ids[key] = await uploadSignalsTable(files.current[key] as File);
      const registered = await registerSignalsDataset({
        fundamentals_file_id: ids.fundamentals,
        forwards_file_id: ids.forwards,
        settlements_file_id: ids.settlements,
        target: target.trim(),
        drivers: drivers.split(',').map((d) => d.trim()).filter(Boolean),
        product_type: productType,
      });
      const registeredModels = registered.models?.length ? registered.models : FALLBACK_MODELS;
      const runModel = registeredModels.includes(model) ? model : registeredModels[0];
      const registeredDates = registered.forecast_dates ?? [];
      const chosen = pickedDates.filter((d) => registeredDates.includes(d)).sort();
      setDataset(registered);
      setModel(runModel);
      setPickedDates(chosen);
      setResult(null);
      setBacktest(null);
      setRanWith(null);
      setScriptText(null);
      setCopyState('idle');
      const started = await startSignalsRun({
        dataset_id: registered.dataset_id,
        model: runModel,
        ...(chosen.length > 0 ? { forecast_dates: chosen } : { n_forecast_dates: nDates }),
      });
      const finished = await waitForSignalsJob<SignalsRunResult>(started.job_id, signal);
      if (signal.aborted) return;
      setResult(finished);
      setRanWith({
        model: runModel,
        nDates,
        chosenDates: chosen.length > 0 ? chosen : null,
        forecastDates: chosen.length > 0 ? chosen : registeredDates.slice(-nDates),
        target: target.trim(),
        drivers: drivers.split(',').map((d) => d.trim()).filter(Boolean),
        productType,
        paths: { fundamentals: fileNames.fundamentals ?? '', forwards: fileNames.forwards ?? '', settlements: fileNames.settlements ?? '' },
      });
      setJobId(started.job_id);
    });

  const runBacktest = () =>
    guard('Running backtest…', async () => {
      if (!dataset || !ranWith) return;
      abort.current = new AbortController();
      const { signal } = abort.current;
      const started = await startSignalsBacktest({
        dataset_id: dataset.dataset_id,
        model: ranWith.model,
        ...(ranWith.chosenDates ? { forecast_dates: ranWith.chosenDates } : { n_forecast_dates: ranWith.nDates }),
        n_folds: nFolds,
      });
      const finished = await waitForSignalsJob<SignalsBacktestResult>(started.job_id, signal);
      if (!signal.aborted) setBacktest(finished);
    });

  const scriptSupported = ranWith !== null && (ranWith.model === 'linear_reg' || ranWith.model === 'rand_forest');

  const copyPython = async () => {
    if (!ranWith || !scriptSupported) return;
    const config: SignalsScriptConfig = {
      fundamentalsPath: ranWith.paths.fundamentals,
      forwardsPath: ranWith.paths.forwards,
      settlementsPath: ranWith.paths.settlements,
      target: ranWith.target,
      drivers: ranWith.drivers,
      productType: ranWith.productType,
      model: ranWith.model as SignalsScriptConfig['model'],
      forecastDates: ranWith.forecastDates,
    };
    const script = generateSignalsScript(config);
    setScriptText(script);
    try {
      await navigator.clipboard.writeText(script);
      setCopyState('copied');
    } catch {
      // Clipboard unavailable (insecure context, denied): show the script to copy by hand.
      setCopyState('fallback');
    }
  };

  const downloadScript = () => {
    if (!scriptText) return;
    const url = URL.createObjectURL(new Blob([scriptText], { type: 'text/x-python' }));
    const link = document.createElement('a');
    link.href = url;
    link.download = 'signals_run.py';
    link.click();
    URL.revokeObjectURL(url);
  };

  const a = result?.assessment;

  return (
    <div className="space-y-6" data-testid="signals-tab">
      <div
        role="note"
        className="rounded-md border border-[color-mix(in_srgb,var(--warning)_40%,transparent)] bg-[color-mix(in_srgb,var(--warning)_10%,transparent)] px-4 py-2 text-sm text-[var(--on-surface)]"
        data-testid="signals-banner"
      >
        {SIGNAL_LABEL}
      </div>

      <p className="text-sm text-[var(--text-secondary)]" data-testid="signals-intro">
        A signal here is the gap between a model&apos;s fair value for a delivery period and the forward price for it,
        tested on whether prices then moved toward the fair value by settlement. It needs three tables of your own:
        fundamentals as they were published at each date, the forward curve seen on each date, and the final
        settlement of each period.
      </p>

      <section className="space-y-4 rounded-lg border border-[var(--border)] p-4" data-testid="signals-inputs">
        <h2 className="flex items-center gap-2 text-base font-semibold">
          <Radio className="h-4 w-4" aria-hidden /> Inputs
        </h2>
        {samples && (
          <div
            className="space-y-2 rounded-md border border-[var(--border)] bg-[var(--bg-tertiary)] p-3 text-sm"
            data-testid="signals-samples"
          >
            <p className="font-medium">No tables yet? Download sample tables</p>
            <p className="text-xs text-[var(--text-muted)]">
              Three made-up tables in the right shape (generated, not market data). Download them, choose them
              below, and run with target <code className="font-mono">{samples.target}</code>, drivers{' '}
              <code className="font-mono">{samples.drivers.join(', ')}</code> and product type{' '}
              {PRODUCT_TYPE_LABELS[samples.product_type] ?? samples.product_type}.
            </p>
            <div className="ipad-portrait-stack flex flex-wrap gap-2">
              {samples.tables.map((table) => (
                <button
                  key={table.key}
                  type="button"
                  onClick={() => downloadSample(table)}
                  data-testid={`signals-sample-${table.key}`}
                  className="ipad-portrait-full shell-hit inline-flex items-center gap-1 rounded border border-[var(--border)] px-3 py-1 text-xs font-medium"
                >
                  <Download className="h-3.5 w-3.5" aria-hidden />
                  {TABLE_LABELS[table.key] ?? table.key} sample (.csv)
                </button>
              ))}
            </div>
            {sampleError && <p role="alert" className="text-xs text-[var(--destructive-text)]">{sampleError}</p>}
          </div>
        )}
        <div className="ipad-portrait-stack grid grid-cols-1 gap-4 md:grid-cols-3">
          {TABLES.map(({ key, label, hint }) => (
            <label key={key} className="ipad-portrait-full block text-sm">
              <span className="font-medium">{label}</span>
              <span className="block text-xs text-[var(--text-muted)]">{hint}</span>
              <input
                type="file"
                accept=".csv"
                data-testid={`signals-file-${key}`}
                className="form-control form-hit mt-1 block w-full text-xs"
                onChange={(event) => {
                  const file = event.target.files?.[0];
                  if (!file) return;
                  files.current[key] = file;
                  setFileNames((prev) => ({ ...prev, [key]: file.name }));
                }}
              />
            </label>
          ))}
        </div>
        <div className="ipad-portrait-stack grid grid-cols-1 gap-4 md:grid-cols-4">
          <label className="ipad-portrait-full block text-sm">
            Target variable
            <input
              value={target}
              onChange={(event) => setTarget(event.target.value)}
              data-testid="signals-target"
              className="form-control form-hit mt-1 w-full rounded border border-[var(--border)] bg-transparent px-2 py-1"
            />
          </label>
          <label className="ipad-portrait-full block text-sm md:col-span-2">
            Driver variables (comma separated)
            <input
              value={drivers}
              onChange={(event) => setDrivers(event.target.value)}
              data-testid="signals-drivers"
              className="form-control form-hit mt-1 w-full rounded border border-[var(--border)] bg-transparent px-2 py-1"
            />
          </label>
          <label className="ipad-portrait-full block text-sm">
            Product type
            <select
              value={productType}
              onChange={(event) => setProductType(event.target.value as typeof productType)}
              data-testid="signals-product-type"
              className="form-control form-hit mt-1 w-full rounded border border-[var(--border)] bg-transparent px-2 py-1"
            >
              <option value="outright">Outright</option>
              <option value="spread">Spread</option>
              <option value="margin">Margin</option>
            </select>
          </label>
          <label className="ipad-portrait-full block text-sm">
            Fair-value model
            <select
              value={model}
              onChange={(event) => setModel(event.target.value)}
              data-testid="signals-model"
              className="form-control form-hit mt-1 w-full rounded border border-[var(--border)] bg-transparent px-2 py-1"
            >
              {modelIds.map((id) => (
                <option key={id} value={id}>
                  {MODEL_LABELS[id] ?? id}
                </option>
              ))}
            </select>
          </label>
          <label className="ipad-portrait-full block text-sm">
            Forecast dates
            <input
              type="number"
              min={6}
              max={120}
              value={nDates}
              onChange={(event) => setNDates(Number(event.target.value))}
              data-testid="signals-n-dates"
              className="form-control form-hit mt-1 w-full rounded border border-[var(--border)] bg-transparent px-2 py-1"
            />
          </label>
        </div>
        <div className="ipad-portrait-stack grid grid-cols-1 gap-4 md:grid-cols-4">
          <label className="ipad-portrait-full block text-sm md:col-span-3">
            Pick forecast dates (optional; none = the last {nDates})
            {/* H-P1-72: on touch, the native multiple <select> becomes a picker with
                small rows, so the form-hit MultiSelect takes its place (same data). */}
            {coarsePointer ? (
              <MultiSelect
                id="signals-forecast-dates-picker"
                aria-label="Pick forecast dates"
                options={serverDates.map((d) => ({ label: d, value: d }))}
                value={pickedDates}
                onChange={setPickedDates}
                disabled={serverDates.length === 0}
                placeholder="All recent dates"
                maxDisplayed={4}
              />
            ) : (
            <select
                multiple
                value={pickedDates}
                disabled={serverDates.length === 0}
                onChange={(event) => setPickedDates(Array.from(event.target.selectedOptions, (o) => o.value))}
                data-testid="signals-forecast-dates"
                className="mt-1 h-24 w-full rounded border border-[var(--border)] bg-transparent px-2 py-1"
              >
                {serverDates.map((d) => (
                  <option key={d} value={d}>{d}</option>
                ))}
              </select>
            )}
            {serverDates.length === 0 && (
              <span className="block text-xs text-[var(--text-muted)]">Available after the first run registers your data.</span>
            )}
          </label>
          <label className="ipad-portrait-full block text-sm">
            Backtest folds
            <input
              type="number"
              min={2}
              max={12}
              value={nFolds}
              onChange={(event) => setNFolds(Number(event.target.value))}
              data-testid="signals-n-folds"
              className="form-control form-hit mt-1 w-full rounded border border-[var(--border)] bg-transparent px-2 py-1"
            />
          </label>
        </div>
        <p className="text-xs text-[var(--text-muted)]">
          The model is refit at each forecast date using only data published by then.
        </p>
        <div className="ipad-portrait-stack flex gap-3">
          <button
            type="button"
            disabled={!ready || busy !== null}
            onClick={run}
            data-testid="signals-run"
            className="ipad-portrait-full shell-hit rounded bg-[var(--primary)] px-4 py-2 text-sm font-medium text-[var(--on-primary)] disabled:opacity-50"
          >
            Run signals
          </button>
          <button
            type="button"
            disabled={!result || busy !== null}
            onClick={runBacktest}
            data-testid="signals-backtest"
            className="ipad-portrait-full shell-hit rounded border border-[var(--border)] px-4 py-2 text-sm font-medium disabled:opacity-50"
          >
            Backtest by fold
          </button>
          <button
            type="button"
            disabled={!scriptSupported || busy !== null}
            onClick={copyPython}
            data-testid="signals-copy-python"
            className="ipad-portrait-full shell-hit rounded border border-[var(--border)] px-4 py-2 text-sm font-medium disabled:opacity-50"
          >
            Copy as Python
          </button>
        </div>
        {copyState === 'copied' && <p role="status" className="text-sm" data-testid="signals-copy-status">Python script copied.</p>}
        {copyState === 'fallback' && scriptText && (
          <div className="space-y-2" data-testid="signals-copy-fallback">
            <p className="text-sm">Clipboard unavailable. Copy the script below or download it.</p>
            <textarea
              readOnly
              value={scriptText}
              rows={10}
              data-testid="signals-script-text"
              className="w-full rounded border border-[var(--border)] bg-transparent p-2 font-mono text-xs"
              onFocus={(event) => event.currentTarget.select()}
            />
            <button type="button" onClick={downloadScript} data-testid="signals-download-python" className="shell-hit rounded border border-[var(--border)] px-3 py-1 text-sm">
              Download .py
            </button>
          </div>
        )}
        {busy && <p role="status" className="text-sm">{busy}</p>}
        {error && <p role="alert" className="rounded-md border border-[color-mix(in_srgb,var(--destructive)_30%,transparent)] bg-[color-mix(in_srgb,var(--destructive)_10%,transparent)] px-3 py-2 text-sm text-[var(--destructive-text)]" data-testid="signals-error">{/404|not found/i.test(error) ? 'Signals are unavailable on this API. The router is mounted only when the process is Python 3.10 or newer.' : error}</p>}
      </section>

      {!result ? (
        <ChartEmptyState
          message="No signals yet"
          reason="Choose the three tables, the target and its drivers, then run."
          height={200}
        />
      ) : (
        <>
          <section className="space-y-3 rounded-lg border border-[var(--border)] p-4" data-testid="signals-summary">
            <h2 className="text-base font-semibold">Signal for {result.assessed_period}</h2>
            <dl className="ipad-portrait-stack grid grid-cols-2 gap-3 text-sm md:grid-cols-4">
              <div><dt className="text-[var(--text-muted)]">Signal direction</dt><dd data-testid="signals-direction">{a?.direction}</dd></div>
              <div><dt className="text-[var(--text-muted)]">Strength</dt><dd>{a?.strength}</dd></div>
              <div><dt className="text-[var(--text-muted)]">Confidence</dt><dd data-testid="signals-confidence">{a?.confidence}</dd></div>
              <div><dt className="text-[var(--text-muted)]">Divergence</dt><dd>{fmt(a?.current_divergence)}</dd></div>
              <div><dt className="text-[var(--text-muted)]">Price convergence to settlement</dt><dd>{fmt(a?.convergence_probability)}</dd></div>
              <div><dt className="text-[var(--text-muted)]">Complete cohorts</dt><dd data-testid="signals-cohorts">{result.n_complete_cohorts}</dd></div>
              <div><dt className="text-[var(--text-muted)]">Forecast dates</dt><dd>{result.n_forecast_dates}</dd></div>
              <div><dt className="text-[var(--text-muted)]">Verdict</dt><dd>{result.overall_verdict}</dd></div>
            </dl>
            <table className="w-full text-sm" data-testid="signals-metrics">
              <thead><tr className="text-left text-[var(--text-muted)]"><th>Metric</th><th>Value</th><th>Cohorts</th></tr></thead>
              <tbody>
                {result.metrics.map((m) => (
                  <tr key={m.metric}><td>{m.metric}</td><td>{fmtMetric(m.value, m.defined)}</td><td>{m.n}</td></tr>
                ))}
              </tbody>
            </table>
            {result.key_findings.length > 0 && (
              <ul className="list-disc pl-5 text-sm">
                {result.key_findings.map((finding) => <li key={finding}>{finding}</li>)}
              </ul>
            )}
            {a && a.warnings.length > 0 && (
              <ul className="list-disc pl-5 text-sm text-[var(--warning-text)]">
                {a.warnings.map((warning) => <li key={warning}>{warning}</li>)}
              </ul>
            )}
          </section>

          {jobId && <SignalsCharts jobId={jobId} kinds={chartKinds} />}

          {backtest && (
            <section className="rounded-lg border border-[var(--border)] p-4" data-testid="signals-backtest-table">
              <h2 className="mb-2 text-base font-semibold">Backtest by fold</h2>
              <table className="w-full text-sm">
                <thead><tr className="text-left text-[var(--text-muted)]"><th>Fold</th><th>Refit date</th><th>Metric</th><th>Value</th><th>Cohorts</th></tr></thead>
                <tbody>
                  {backtest.per_fold.map((row) => (
                    <tr key={`${row.fold}-${row.metric}`}>
                      <td>{row.fold}</td><td>{row.origin.slice(0, 10)}</td><td>{row.metric}</td><td>{fmtMetric(row.value, row.defined)}</td><td>{row.n}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </section>
          )}
        </>
      )}

      {/* The demo on generated data comes after the analyst's own tables, under a
          heading that says what it is. It does not read the tables above. */}
      <section className="space-y-3" aria-labelledby="signals-generated-heading" data-testid="signals-generated">
        <h2 id="signals-generated-heading" className="text-base font-semibold">Try it on generated data</h2>
        <p className="text-sm text-[var(--text-muted)]">
          This workflow makes up its own data, once with a signal planted in the forward curve and once with none, so
          you can see what the method finds in each case. It does not use the tables above.
        </p>
        <AsofWorkflowPanel />
      </section>
    </div>
  );
}
