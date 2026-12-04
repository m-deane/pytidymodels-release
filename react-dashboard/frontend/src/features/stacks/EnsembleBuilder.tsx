/**
 * Ensemble builder over the fitted workflows of one run (`POST /api/stacks/ensemble`).
 *
 * - Simple: py_stacks.SimpleEnsemble (mean / median / custom weights) with
 *   residual-calibrated prediction intervals.
 * - Stack: blend_predictions on out-of-fold member predictions with the
 *   elastic-net blend or a parsnip meta-learner.
 * - Nested: py_stacks.NestedEnsemble per group (average / weighted).
 */
import { useState } from 'react';
import { Loader2 } from 'lucide-react';
import { Card, CardContent, CardHeader } from '../../components/ui/Card';
import { Button } from '../../components/ui/Button';
import {
  buildEnsemble,
  type EnsembleKind,
  type EnsembleRequest,
  type EnsembleResponse,
  type Row,
} from '../../api/diagnostics';

export interface EnsembleBuilderProps {
  jobId: string;
  modelIds: string[];
}

const META_LEARNERS = [
  { value: 'elastic_net', label: 'Elastic net (linear blend)' },
  { value: 'linear_reg', label: 'Linear regression' },
  { value: 'rand_forest', label: 'Random forest' },
  { value: 'boost_tree', label: 'Boosted trees (XGBoost)' },
  { value: 'decision_tree', label: 'Decision tree' },
];

function fmt(v: unknown): string {
  if (typeof v === 'number') return Number.isInteger(v) ? String(v) : v.toFixed(4);
  return v == null ? '—' : String(v);
}

function SimpleTable({ rows, label }: { rows: Row[]; label: string }) {
  if (!rows.length) return null;
  const cols = Object.keys(rows[0]);
  return (
    <div className="overflow-x-auto max-h-72 border border-[var(--border)] rounded-md">
      <table className="w-full text-xs" aria-label={label}>
        <thead className="bg-[var(--surface-2)]">
          <tr>
            {cols.map((c) => (
              <th key={c} className="text-left px-2 py-1 text-[var(--on-surface-muted)]">
                {c}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {rows.map((r, i) => (
            <tr key={i} className="border-t border-[var(--border)]">
              {cols.map((c) => (
                <td key={c} className="px-2 py-1 font-mono text-[var(--on-surface)]">
                  {fmt(r[c])}
                </td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

const selectClass =
  'px-2 py-1 rounded bg-[var(--surface-2)] text-[var(--on-surface)] border border-[var(--border)] text-sm';

export function EnsembleBuilder({ jobId, modelIds }: EnsembleBuilderProps) {
  const [selected, setSelected] = useState<string[]>(modelIds.slice(0, 3));
  const [kind, setKind] = useState<EnsembleKind>('simple');
  const [average, setAverage] = useState<'mean' | 'median'>('mean');
  const [metaLearner, setMetaLearner] = useState('elastic_net');
  const [nestedType, setNestedType] = useState<'average' | 'weighted'>('average');
  const [alpha, setAlpha] = useState(0.05);
  const [result, setResult] = useState<EnsembleResponse | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);

  const toggle = (id: string) =>
    setSelected((prev) => (prev.includes(id) ? prev.filter((m) => m !== id) : [...prev, id]));

  const run = () => {
    setLoading(true);
    setError(null);
    setResult(null);
    const request: EnsembleRequest = { workflow_id: jobId, model_ids: selected, kind, type: average };
    if (kind === 'simple') request.alpha = alpha;
    if (kind === 'stack') request.meta_learner = metaLearner;
    if (kind === 'nested') request.nested_type = nestedType;
    return buildEnsemble(request)
      .then(setResult)
      .catch((e: unknown) => setError(e instanceof Error ? e.message : String(e)))
      .finally(() => setLoading(false));
  };

  const memberRows: Row[] = [
    ...(result?.member_metrics ?? []).map((m) => ({ model: m.model, rmse: m.rmse, mae: m.mae, r_squared: m.r_squared })),
    ...(result?.ensemble_metrics
      ? [{ model: 'ENSEMBLE', rmse: result.ensemble_metrics.rmse, mae: result.ensemble_metrics.mae, r_squared: result.ensemble_metrics.r_squared }]
      : []),
  ];

  return (
    <Card>
      <CardHeader>
        <h3 className="text-sm font-semibold text-[var(--on-surface)]">Ensemble fitted models</h3>
        <p className="text-xs text-[var(--text-muted)]">
          Combine this run's fitted workflows: averaging, stacking with a meta-learner, or per-group (nested) ensembles.
        </p>
      </CardHeader>
      <CardContent className="space-y-3">
        <fieldset className="flex flex-wrap gap-3 text-sm" aria-label="Ensemble members">
          {modelIds.map((id) => (
            <label key={id} className="flex items-center gap-1.5 text-[var(--on-surface)]">
              <input type="checkbox" checked={selected.includes(id)} onChange={() => toggle(id)} />
              {id}
            </label>
          ))}
        </fieldset>
        <div className="flex flex-wrap items-center gap-3 text-xs text-[var(--on-surface-muted)]">
          <label className="flex items-center gap-1.5">
            Kind
            <select aria-label="Ensemble kind" className={selectClass} value={kind} onChange={(e) => setKind(e.target.value as EnsembleKind)}>
              <option value="simple">Average</option>
              <option value="stack">Stack (meta-learner)</option>
              <option value="nested">Nested (per group)</option>
            </select>
          </label>
          {kind !== 'stack' && (
            <label className="flex items-center gap-1.5">
              Combine
              <select aria-label="Average type" className={selectClass} value={average} onChange={(e) => setAverage(e.target.value as 'mean' | 'median')}>
                <option value="mean">Mean</option>
                <option value="median">Median</option>
              </select>
            </label>
          )}
          {kind === 'simple' && (
            <label className="flex items-center gap-1.5">
              Interval alpha
              <input
                aria-label="Interval alpha"
                type="number"
                step={0.01}
                min={0.01}
                max={0.5}
                value={alpha}
                onChange={(e) => setAlpha(Number(e.target.value) || 0.05)}
                className={`${selectClass} w-20`}
              />
            </label>
          )}
          {kind === 'stack' && (
            <label className="flex items-center gap-1.5">
              Meta-learner
              <select aria-label="Meta-learner" className={selectClass} value={metaLearner} onChange={(e) => setMetaLearner(e.target.value)}>
                {META_LEARNERS.map((m) => (
                  <option key={m.value} value={m.value}>
                    {m.label}
                  </option>
                ))}
              </select>
            </label>
          )}
          {kind === 'nested' && (
            <label className="flex items-center gap-1.5">
              Per-group rule
              <select aria-label="Nested type" className={selectClass} value={nestedType} onChange={(e) => setNestedType(e.target.value as 'average' | 'weighted')}>
                <option value="average">Average</option>
                <option value="weighted">Weighted by rank</option>
              </select>
            </label>
          )}
          <Button onClick={run} disabled={loading || selected.length < 2}>
            {loading ? <Loader2 className="w-4 h-4 animate-spin" /> : 'Build ensemble'}
          </Button>
        </div>
        {selected.length < 2 && <p className="text-xs text-[var(--text-muted)]">Select at least two models.</p>}
        {error && (
          <p role="alert" className="text-sm text-[var(--destructive-text)]">
            {error}
          </p>
        )}
        {result && (
          <div className="space-y-3" data-testid="ensemble-result">
            <p className="text-xs text-[var(--text-muted)]">
              {result.selection?.ranked_on === 'earlier_half'
                ? `Scored on the later half of each group's ${result.eval_split} rows; the earlier half ranked the members.`
                : `Scored on the ${result.eval_split} rows.`}
              {result.kind === 'stack' && ' Meta-learner trained on out-of-fold member predictions.'}
            </p>
            {result.interval && (
              <p className="text-sm text-[var(--on-surface)]">
                {Math.round((1 - result.interval.alpha) * 100)}% interval coverage {(result.interval.coverage * 100).toFixed(1)}% · mean width{' '}
                {result.interval.mean_width.toFixed(3)}
              </p>
            )}
            <SimpleTable rows={memberRows} label="Member and ensemble metrics" />
            {result.weights && result.weights.length > 0 && <SimpleTable rows={result.weights} label="Ensemble weights" />}
            {result.accuracy && <SimpleTable rows={result.accuracy} label="Per-group accuracy" />}
            {result.warnings.map((w) => (
              <p key={w} className="text-xs text-[var(--warning-text)]">
                {w}
              </p>
            ))}
          </div>
        )}
      </CardContent>
    </Card>
  );
}

export default EnsembleBuilder;
