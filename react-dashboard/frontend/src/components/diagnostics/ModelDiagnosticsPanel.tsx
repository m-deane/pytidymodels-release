/**
 * Per-model diagnostics for one stored fit: Influence (linear_reg / glm),
 * Curves (py_yardstick.curves), Rules (tree models and rule_fit) and
 * Importance (permutation importance at the original or derived level).
 *
 * All numbers come from `/api/diagnostics/*` and `/api/whatif/sensitivity`;
 * nothing is computed or approximated client-side.
 */
import { createContext, useContext, useEffect, useMemo, useState } from 'react';
import { Loader2 } from 'lucide-react';
import { SafePlot as Plot } from '../charts/SafePlot';
import { getPlotlySemanticColors } from '../charts/plotlyTheme';
import { MODEBAR_TITLE_MARGIN_TOP, plotConfig, titleBelowModebar } from '../charts/plotTheme';
import {
  column,
  getCurves,
  getDiagnosticsCapabilities,
  getInfluence,
  getRules,
  parseThreshold,
  type CurveName,
  type CurvesResponse,
  type DiagnosticsCapabilities,
  type InfluenceResponse,
  type PooledDiagnosticsFields,
  type Row,
  type RulesResponse,
} from '../../api/diagnostics';
import { whatIfSensitivity, type SensitivityResponse } from '../../api/whatif';
import { Badge } from '../ui/Badge';
import { curveStat, defaultCurveSplit } from './curveStats';

export interface ModelDiagnosticsPanelProps {
  jobId: string;
  modelId: string;
  group?: string | null;
  /**
   * What to call a model fitted on every group when the selected group has no
   * model of its own: 'global' for a global fit, 'pooled' otherwise.
   */
  pooledModelName?: 'pooled' | 'global';
}

/** Name of the one-model-for-every-group fit in the notes of the views. */
const PooledModelName = createContext<'pooled' | 'global'>('pooled');

type TabId = 'influence' | 'curves' | 'rules' | 'importance';

const PLOT_LAYOUT = {
  margin: { t: MODEBAR_TITLE_MARGIN_TOP, b: 50, l: 60, r: 20 },
  height: 360,
  legend: { orientation: 'h' as const, y: -0.25 },
};
const PLOT_CONFIG = plotConfig();

function errorText(err: unknown): string {
  return err instanceof Error ? err.message : String(err);
}

function fmt(value: unknown, digits = 4): string {
  if (typeof value === 'number') return Number.isInteger(value) ? String(value) : value.toFixed(digits);
  if (typeof value === 'boolean') return value ? 'yes' : 'no';
  return value == null ? '—' : String(value);
}

function Spinner() {
  return (
    <div className="flex items-center justify-center py-10" role="status" aria-label="Loading">
      <Loader2 className="w-6 h-6 animate-spin text-[var(--accent-text)]" />
    </div>
  );
}

function ErrorNote({ message }: { message: string }) {
  return (
    <p role="alert" className="text-sm text-[var(--destructive-text)] py-3">
      {message}
    </p>
  );
}

/**
 * For a group with no model of its own: which rows of the pooled model (one
 * model fitted on every group) the view above is computed on.
 */
function PooledRowsNote({
  flags,
  group,
  rows,
}: {
  flags: PooledDiagnosticsFields | null | undefined;
  group?: string | null;
  rows: string;
}) {
  const model = useContext(PooledModelName);
  if (!flags?.pooled || !group) return null;
  return (
    <p className="text-xs text-[var(--on-surface-muted)]" data-testid="diagnostics-rows-scope">
      {flags.pooled_scope === 'group'
        ? `Computed on ${group}'s ${rows} of the ${model} model.`
        : `Computed on every group's ${rows} of the ${model} model: this fit does not record which group each row belongs to.`}
    </p>
  );
}

function RowsTable({ rows, columns, caption }: { rows: Row[]; columns: string[]; caption: string }) {
  return (
    <div className="overflow-x-auto max-h-80 border border-[var(--border)] rounded-md">
      <table className="w-full text-xs" aria-label={caption}>
        <thead className="bg-[var(--surface-2)] sticky top-0">
          <tr>
            {columns.map((c) => (
              <th key={c} className="text-left px-2 py-1 font-semibold text-[var(--on-surface-muted)]">
                {c}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {rows.map((row, i) => (
            <tr key={i} className="border-t border-[var(--border)]">
              {columns.map((c) => (
                <td key={c} className="px-2 py-1 text-[var(--on-surface)] font-mono">
                  {fmt(row[c])}
                </td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

// ------------------------------------------------------------------ Influence

function InfluenceView({ target }: { target: { workflow_id: string; model_id: string; group_val?: string | null } }) {
  const [cooks, setCooks] = useState('4/n');
  const [resid, setResid] = useState('3');
  const [leverage, setLeverage] = useState('');
  const [data, setData] = useState<InfluenceResponse | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);

  const run = () => {
    setLoading(true);
    setError(null);
    const residValue = parseThreshold(resid);
    getInfluence({
      ...target,
      cooks_threshold: parseThreshold(cooks),
      resid_threshold: typeof residValue === 'number' ? residValue : null,
      leverage_threshold: parseThreshold(leverage),
    })
      .then(setData)
      .catch((e) => setError(errorText(e)))
      .finally(() => setLoading(false));
  };

  // eslint-disable-next-line react-hooks/exhaustive-deps
  useEffect(run, [target.workflow_id, target.model_id, target.group_val]);

  const colors = getPlotlySemanticColors();
  const flagged = data ? data.points.filter((p) => p.flagged) : [];
  const normal = data ? data.points.filter((p) => !p.flagged) : [];
  return (
    <div className="space-y-3">
      <div className="flex flex-wrap items-end gap-3 text-xs">
        {[
          ['Cook\'s D >', cooks, setCooks, 'cooks-threshold'],
          ['|Student resid| >', resid, setResid, 'resid-threshold'],
          ['Leverage >', leverage, setLeverage, 'leverage-threshold'],
        ].map(([label, value, setter, id]) => (
          <label key={id as string} className="flex flex-col gap-1 text-[var(--on-surface-muted)]">
            {label as string}
            <input
              aria-label={label as string}
              className="w-24 px-2 py-1 rounded bg-[var(--surface-2)] text-[var(--on-surface)] border border-[var(--border)]"
              value={value as string}
              placeholder="off"
              onChange={(e) => (setter as (v: string) => void)(e.target.value)}
            />
          </label>
        ))}
        <button
          type="button"
          onClick={run}
          className="px-3 py-1.5 rounded-md bg-[var(--primary)] text-[var(--on-primary)] font-medium"
        >
          Apply
        </button>
        <span className="text-[var(--text-faint)]">Thresholds accept numbers or "4/n", "2p/n"; blank disables a rule.</span>
      </div>
      {loading && <Spinner />}
      {error && <ErrorNote message={error} />}
      {data && !loading && (
        <>
          <PooledRowsNote flags={data} group={target.group_val} rows="training rows" />
          <p className="text-sm text-[var(--on-surface)]">
            {data.n_flagged} of {data.n} training rows flagged as influential or outlying.
          </p>
          <Plot
            data={[
              {
                type: 'scatter',
                mode: 'markers',
                name: 'Rows',
                x: column(normal, 'leverage'),
                y: column(normal, 'student_resid'),
                marker: { size: 7, opacity: 0.6, color: colors.positive },
                text: normal.map((p) => `row ${p.row} · Cook's D ${fmt(p.cooks_d)}`),
              },
              {
                type: 'scatter',
                mode: 'markers',
                name: 'Flagged',
                x: column(flagged, 'leverage'),
                y: column(flagged, 'student_resid'),
                marker: { size: 10, color: colors.negative, symbol: 'diamond' },
                text: flagged.map((p) => `row ${p.row} · Cook's D ${fmt(p.cooks_d)}`),
              },
            ]}
            layout={{
              ...PLOT_LAYOUT,
              title: titleBelowModebar('Studentized residual vs leverage'),
              xaxis: { title: { text: 'Leverage (hat value)' } },
              yaxis: { title: { text: 'Studentized residual' } },
            }}
            config={PLOT_CONFIG}
            style={{ width: '100%' }}
          />
          <Plot
            data={[
              {
                type: 'bar',
                x: column(data.points, 'row'),
                y: column(data.points, 'cooks_d'),
                marker: { color: data.points.map((p) => (p.flagged ? colors.negative : colors.neutral)) },
                name: "Cook's distance",
              },
            ]}
            layout={{
              ...PLOT_LAYOUT,
              title: titleBelowModebar("Cook's distance by row"),
              xaxis: { title: { text: 'Training row' } },
              yaxis: { title: { text: "Cook's D" } },
            }}
            config={PLOT_CONFIG}
            style={{ width: '100%' }}
          />
          {data.flagged.length > 0 && (
            <RowsTable
              caption="Flagged rows"
              rows={data.flagged}
              columns={Object.keys(data.flagged[0])}
            />
          )}
        </>
      )}
    </div>
  );
}

// -------------------------------------------------------------------- Request

type RequestState<T> = { key: string; data: T | null; error: string | null };

/**
 * Fetch whenever `key` changes. State is written only from promise callbacks;
 * "loading" is derived (the settled key differs from the requested key), and an
 * error belongs to the key that produced it, so a new request clears it.
 */
function useKeyedRequest<T>(
  key: string,
  fetcher: () => Promise<T>,
  onSuccess?: (data: T) => void,
): { data: T | null; error: string | null; loading: boolean } {
  const [state, setState] = useState<RequestState<T>>({ key: '', data: null, error: null });

  useEffect(() => {
    let cancelled = false;
    fetcher()
      .then((d) => {
        if (cancelled) return;
        setState({ key, data: d, error: null });
        onSuccess?.(d);
      })
      .catch((e) => {
        if (!cancelled) setState((prev) => ({ key, data: prev.data, error: errorText(e) }));
      });
    return () => {
      cancelled = true;
    };
  }, [key]); // eslint-disable-line react-hooks/exhaustive-deps

  const settled = state.key === key;
  return { data: state.data, error: settled ? state.error : null, loading: !settled };
}

/** Order curve points by `key` ascending (stable) so a line trace never doubles back. */
function sortPointsBy<R extends Record<string, unknown>>(rows: R[], key: string): R[] {
  return rows
    .map((row, i) => ({ row, i }))
    .sort((a, b) => {
      const av = typeof a.row[key] === 'number' ? (a.row[key] as number) : Number.POSITIVE_INFINITY;
      const bv = typeof b.row[key] === 'number' ? (b.row[key] as number) : Number.POSITIVE_INFINITY;
      return av === bv ? a.i - b.i : av - bv;
    })
    .map((e) => e.row);
}

// --------------------------------------------------------------------- Curves

const CURVE_SPECS: Record<CurveName, { title: string; x: string; y: string[]; xLabel: string; yLabel: string }> = {
  rec: { title: 'REC curve', x: 'tolerance', y: ['accuracy'], xLabel: 'Error tolerance', yLabel: 'Share within tolerance' },
  rroc: { title: 'Regression ROC', x: 'over', y: ['under'], xLabel: 'Over-prediction', yLabel: 'Under-prediction' },
  halfnormal: {
    title: 'Half-normal plot with envelope',
    x: 'theoretical',
    y: ['residual', 'lower', 'median', 'upper'],
    xLabel: 'Half-normal quantile',
    yLabel: '|Standardized residual|',
  },
  gain: { title: 'Cumulative gain', x: 'percent_tested', y: ['percent_found'], xLabel: '% tested', yLabel: '% found' },
  lift: { title: 'Lift', x: 'percent_tested', y: ['lift'], xLabel: '% tested', yLabel: 'Lift' },
  ecdf: { title: 'Residual ECDF', x: 'residual', y: ['ecdf'], xLabel: 'Residual', yLabel: 'ECDF' },
  pr: { title: 'Precision-recall', x: 'recall', y: ['precision'], xLabel: 'Recall', yLabel: 'Precision' },
};

/** One summary figure of the Curves view: a readable name, its value and a reading. */
function CurveStatValue({ stat, value }: { stat: string; value: string }) {
  const { label, hint } = curveStat(stat);
  return (
    <span title={hint || undefined} data-testid={`curve-stat-${stat}`}>
      <span className="text-[var(--on-surface-muted)]">{label}</span> {value}
    </span>
  );
}

function CurvesView({ target, splits }: { target: { workflow_id: string; model_id: string; group_val?: string | null }; splits: string[] }) {
  const [split, setSplit] = useState<'train' | 'test' | 'all'>(defaultCurveSplit(splits));
  const { data, error, loading } = useKeyedRequest<CurvesResponse>(
    JSON.stringify([target.workflow_id, target.model_id, target.group_val ?? null, split]),
    () => getCurves({ ...target, split }),
  );

  const names = data ? (Object.keys(data.curves) as CurveName[]) : [];
  return (
    <div className="space-y-3">
      <label className="flex items-center gap-2 text-xs text-[var(--on-surface-muted)]">
        Split
        <select
          aria-label="Curve split"
          value={split}
          onChange={(e) => setSplit(e.target.value as 'train' | 'test' | 'all')}
          className="px-2 py-1 rounded bg-[var(--surface-2)] text-[var(--on-surface)] border border-[var(--border)]"
        >
          {['train', 'test', 'all'].map((s) => (
            <option key={s} value={s} disabled={s !== 'all' && splits.length > 0 && !splits.includes(s)}>
              {s}
            </option>
          ))}
        </select>
      </label>
      {loading && <Spinner />}
      {error && <ErrorNote message={error} />}
      {data && !loading && (
        <>
          <PooledRowsNote flags={data} group={target.group_val} rows={`${data.split} rows`} />
          <div className="flex flex-wrap gap-4 text-xs text-[var(--on-surface)]">
            <span>
              {data.n} rows · {data.mode === 'binary' ? 'binary outcome' : 'regression'}
            </span>
            {data.auprc != null && <CurveStatValue stat="auprc" value={fmt(data.auprc)} />}
            {data.curves.rec?.attrs.aoc != null && (
              <CurveStatValue stat="rec_aoc" value={fmt(data.curves.rec.attrs.aoc)} />
            )}
            {data.curves.halfnormal?.attrs.coverage != null && (
              <CurveStatValue
                stat="envelope_coverage"
                value={fmt(data.curves.halfnormal.attrs.coverage, 3)}
              />
            )}
            {data.trend_score?.map((r) => (
              <CurveStatValue key={String(r.metric)} stat={String(r.metric)} value={fmt(r.value)} />
            ))}
          </div>
          {Object.entries(data.errors).map(([name, msg]) => (
            <ErrorNote key={name} message={`${name}: ${msg}`} />
          ))}
          <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
            {names.map((name) => {
              const spec = CURVE_SPECS[name];
              const rawPoints = data.curves[name]?.points ?? [];
              const points = name === 'ecdf' ? sortPointsBy(rawPoints, spec.x) : rawPoints;
              const halfnormal = name === 'halfnormal';
              return (
                <div key={name} data-testid={`curve-${name}`}>
                  <Plot
                    data={spec.y.map((key) => ({
                      type: 'scatter' as const,
                      mode: (halfnormal && key === 'residual' ? 'markers' : 'lines') as 'markers' | 'lines',
                      name: key,
                      x: column(points, spec.x),
                      y: column(points, key),
                      line: halfnormal && key !== 'residual' ? { dash: key === 'median' ? 'dot' : 'dash', width: 1 } : undefined,
                    }))}
                    layout={{
                      ...PLOT_LAYOUT,
                      title: titleBelowModebar(spec.title),
                      xaxis: { title: { text: spec.xLabel } },
                      yaxis: { title: { text: spec.yLabel } },
                      showlegend: spec.y.length > 1,
                    }}
                    config={PLOT_CONFIG}
                    style={{ width: '100%' }}
                  />
                </div>
              );
            })}
          </div>
        </>
      )}
    </div>
  );
}

// ---------------------------------------------------------------------- Rules

function RulesView({ target, nTrees }: { target: { workflow_id: string; model_id: string; group_val?: string | null }; nTrees: number }) {
  const pooledModel = useContext(PooledModelName);
  const [tree, setTree] = useState(0);
  const { data, error, loading } = useKeyedRequest<RulesResponse>(
    JSON.stringify([target.workflow_id, target.model_id, target.group_val ?? null, tree]),
    () => getRules({ ...target, tree }),
  );

  return (
    <div className="space-y-3">
      {nTrees > 1 && (
        <label className="flex items-center gap-2 text-xs text-[var(--on-surface-muted)]">
          Tree
          <input
            type="number"
            aria-label="Tree index"
            min={0}
            max={nTrees - 1}
            value={tree}
            onChange={(e) => setTree(Math.max(0, Math.min(nTrees - 1, Number(e.target.value) || 0)))}
            className="w-20 px-2 py-1 rounded bg-[var(--surface-2)] text-[var(--on-surface)] border border-[var(--border)]"
          />
          <span>of {nTrees}</span>
        </label>
      )}
      {loading && <Spinner />}
      {error && <ErrorNote message={error} />}
      {data && !loading && (
        <>
          {data.pooled && (
            <p className="text-xs text-[var(--on-surface-muted)]" data-testid="diagnostics-rows-scope">
              The {pooledModel} model's rules: they are the same for every group.
            </p>
          )}
          <p className="text-sm text-[var(--on-surface)]">
            {data.n_rules} leaf rules in tree {data.tree}. Predictors used by this tree:{' '}
            <strong>{data.active_predictors_tree.join(', ') || 'none'}</strong>
            {data.n_trees > 1 && (
              <>
                {' '}· across all trees: <strong>{data.active_predictors.join(', ') || 'none'}</strong>
              </>
            )}
          </p>
          <RowsTable
            caption="Leaf rules"
            rows={data.rules}
            columns={data.rules.length ? Object.keys(data.rules[0]).filter((c) => c !== 'tree') : []}
          />
        </>
      )}
    </div>
  );
}

// ----------------------------------------------------------------- Importance

function ImportanceView({
  target,
  pooled,
}: {
  target: { workflow_id: string; model_id: string; group_val?: string | null };
  /** The selected group is scored with the pooled model, on its own rows. */
  pooled: boolean;
}) {
  const [level, setLevel] = useState<'original' | 'derived'>('original');
  const [rollup, setRollup] = useState(true);
  const { data, error, loading } = useKeyedRequest<SensitivityResponse>(
    JSON.stringify([target.workflow_id, target.model_id, target.group_val ?? null, level, rollup]),
    () => whatIfSensitivity({ ...target, method: 'pfi', feature_level: level, rollup }),
  );

  const scores = [...(data?.scores ?? [])].sort((a, b) => (a.importance ?? 0) - (b.importance ?? 0));
  return (
    <div className="space-y-3">
      <div className="flex flex-wrap items-center gap-4 text-xs text-[var(--on-surface-muted)]">
        <label className="flex items-center gap-2">
          Feature level
          <select
            aria-label="PFI feature level"
            value={level}
            onChange={(e) => setLevel(e.target.value as 'original' | 'derived')}
            className="px-2 py-1 rounded bg-[var(--surface-2)] text-[var(--on-surface)] border border-[var(--border)]"
          >
            <option value="original">Original predictors</option>
            <option value="derived">Derived model columns</option>
          </select>
        </label>
        {level === 'derived' && (
          <label className="flex items-center gap-2">
            <input type="checkbox" checked={rollup} onChange={(e) => setRollup(e.target.checked)} aria-label="Roll up to parents" />
            Roll up to parent columns
          </label>
        )}
      </div>
      {loading && <Spinner />}
      {error && <ErrorNote message={error} />}
      {data && !loading && (
        <PooledRowsNote
          flags={{ pooled, pooled_scope: 'group' }}
          group={target.group_val}
          rows="training rows"
        />
      )}
      {data && !loading && scores.length > 0 && (
        <Plot
          data={[
            {
              type: 'bar',
              orientation: 'h',
              y: scores.map((s) => s.feature),
              x: scores.map((s) => s.importance ?? null),
              error_x: { type: 'data', array: scores.map((s) => s.importance_std ?? 0), visible: true },
              marker: { color: getPlotlySemanticColors().positive },
            },
          ]}
          layout={{
            ...PLOT_LAYOUT,
            height: Math.max(260, scores.length * 26 + 80),
            title: titleBelowModebar(`Permutation importance (${data.feature_level ?? level})`),
            margin: { ...PLOT_LAYOUT.margin, l: 140 },
            xaxis: { title: { text: 'Importance' } },
          }}
          config={PLOT_CONFIG}
          style={{ width: '100%' }}
        />
      )}
    </div>
  );
}

// ---------------------------------------------------------------------- Panel

export function ModelDiagnosticsPanel({
  jobId,
  modelId,
  group,
  pooledModelName = 'pooled',
}: ModelDiagnosticsPanelProps) {
  const target = useMemo(
    () => ({ workflow_id: jobId, model_id: modelId, group_val: group ?? null }),
    [jobId, modelId, group],
  );
  const [tab, setTab] = useState<TabId>('curves');
  const {
    data: caps,
    error: capsError,
    loading: capsLoading,
  } = useKeyedRequest<DiagnosticsCapabilities>(
    JSON.stringify([target.workflow_id, target.model_id, target.group_val ?? null]),
    () => getDiagnosticsCapabilities(target),
    (c) => setTab(c.has_influence ? 'influence' : 'curves'),
  );

  if (capsError) return <ErrorNote message={capsError} />;
  if (capsLoading || !caps) return <Spinner />;

  const tabs: Array<{ id: TabId; label: string }> = [
    ...(caps.has_influence ? [{ id: 'influence' as const, label: 'Influence' }] : []),
    { id: 'curves', label: 'Curves' },
    ...(caps.supports_rules ? [{ id: 'rules' as const, label: 'Rules' }] : []),
    { id: 'importance', label: 'Importance' },
  ];

  return (
    <div className="space-y-4" data-testid="model-diagnostics-panel">
      {caps.pooled && group && (
        <div
          className="flex flex-wrap items-center gap-2 text-xs text-[var(--on-surface-muted)]"
          data-testid="diagnostics-scope"
        >
          <Badge variant="info" size="sm" className="whitespace-nowrap">
            {pooledModelName} · all groups
          </Badge>
          <span>
            {group} has no model of its own: these diagnostics come from the {pooledModelName} model
            fitted on all groups.
          </span>
        </div>
      )}
      <div className="flex flex-wrap items-center gap-2" role="tablist" aria-label="Model diagnostics">
        {tabs.map((t) => (
          <button
            key={t.id}
            type="button"
            role="tab"
            aria-selected={tab === t.id}
            onClick={() => setTab(t.id)}
            className={`px-3 py-1.5 rounded-md text-sm font-medium border-l-2 ${
              tab === t.id
                ? 'bg-[var(--surface-2)] text-[var(--accent-text)] border-[var(--primary)]'
                : 'bg-[var(--surface-2)] text-[var(--on-surface-muted)] border-transparent'
            }`}
          >
            {t.label}
          </button>
        ))}
        <span className="text-xs text-[var(--text-faint)] ml-auto">
          {caps.model_type}
          {caps.engine ? ` · ${caps.engine}` : ''}
        </span>
      </div>
      <div role="tabpanel">
        <PooledModelName.Provider value={pooledModelName}>
          {tab === 'influence' && <InfluenceView target={target} />}
          {tab === 'curves' && <CurvesView target={target} splits={caps.splits} />}
          {tab === 'rules' && <RulesView target={target} nTrees={caps.n_trees} />}
          {tab === 'importance' && <ImportanceView target={target} pooled={Boolean(caps.pooled)} />}
        </PooledModelName.Provider>
      </div>
    </div>
  );
}

export default ModelDiagnosticsPanel;
