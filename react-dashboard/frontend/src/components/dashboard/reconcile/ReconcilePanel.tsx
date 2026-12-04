/**
 * ReconcilePanel
 * Hierarchical time-series reconciliation: check coherence, run a method,
 * or compare all methods side-by-side.
 */

import { useState, useCallback, useEffect } from 'react';
import {
  GitMerge,
  CheckCircle2,
  XCircle,
  Loader2,
  AlertCircle,
  Info,
  ChevronDown,
  ChevronRight,
  BarChart3,
  ArrowRightLeft,
  ShieldCheck,
} from 'lucide-react';
import { clsx } from 'clsx';
import { Card, CardHeader, CardContent } from '../../ui/Card';
import { Button } from '../../ui/Button';
import { Badge } from '../../ui/Badge';
import { EmptyState } from '../../common/EmptyState';
import { useResultsStore } from '../../../store/resultsStore';
import { useWorkflowStore } from '../../../store/workflowStore';
import type { WorkflowResult } from '../../../types/modelResults';
import {
  getReconcileMethods,
  runReconciliation,
  compareReconciliation,
  checkCoherence,
} from '../../../api/reconcile';
import type {
  ReconcileMethodInfo,
  ReconcileResult,
  CompareReconcileResult,
  CoherenceResult,
} from '../../../types';
import {
  NOTHING_TO_RECONCILE_TEXT,
  isNoOpComparison,
  isNoOpReconciliation,
  reconcileLayout,
} from './reconcileHelpers';

// ─── helpers ─────────────────────────────────────────────────────────────────

function fmt(v: number): string {
  if (Math.abs(v) >= 1000) return v.toLocaleString(undefined, { maximumFractionDigits: 1 });
  return v.toFixed(3);
}

function CoherenceBadge({ ok }: { ok: boolean }) {
  return ok ? (
    <Badge variant="success" className="flex items-center gap-1">
      <CheckCircle2 className="w-3 h-3" /> Coherent
    </Badge>
  ) : (
    <Badge variant="error" className="flex items-center gap-1">
      <XCircle className="w-3 h-3" /> Incoherent
    </Badge>
  );
}

// Series table: base vs reconciled vs adjustment
function SeriesTable({ result }: { result: ReconcileResult }) {
  const [expanded, setExpanded] = useState(false);
  const series = Object.keys(result.adjustment_magnitude).sort((a, b) => {
    // Show total first, then sort by adjustment magnitude desc
    if (a === 'Total') return -1;
    if (b === 'Total') return 1;
    return result.adjustment_magnitude[b] - result.adjustment_magnitude[a];
  });

  const visible = expanded ? series : series.slice(0, 8);

  const rowValues = (name: string) => {
    const base = result.base_forecasts[name];
    const rec = result.reconciled_forecasts[name];
    const adj = result.adjustment_magnitude[name] ?? 0;
    const baseMean = base ? base.reduce((s, v) => s + v, 0) / base.length : null;
    const recMean = rec ? rec.reduce((s, v) => s + v, 0) / rec.length : null;
    return { baseMean, recMean, adj };
  };

  return (
    <div className="mt-3 space-y-1">
      {/* Landscape: the four-column table. */}
      <div className="ipad-portrait-hide space-y-1">
        <div className="grid grid-cols-4 gap-2 px-2 py-1 text-xs font-medium text-[var(--text-muted)] border-b border-[var(--border-primary)]">
          <span>Series</span>
          <span className="text-right">Base (mean)</span>
          <span className="text-right">Reconciled (mean)</span>
          <span className="text-right">Adjustment</span>
        </div>
        {visible.map((name) => {
          const { baseMean, recMean, adj } = rowValues(name);
          return (
            <div key={name} className="grid grid-cols-4 gap-2 px-2 py-1 text-xs rounded hover:bg-[var(--bg-tertiary)]">
              <span className="font-mono truncate text-[var(--text-primary)]">{name}</span>
              <span className="text-right text-[var(--text-secondary)]">{baseMean !== null ? fmt(baseMean) : '—'}</span>
              <span className="text-right text-[var(--accent-text)]">{recMean !== null ? fmt(recMean) : '—'}</span>
              <span
                className={clsx(
                  'text-right font-medium',
                  adj > 0.01 ? 'text-[var(--warning-text)]' : 'text-[var(--text-muted)]'
                )}
              >
                {fmt(adj)}
              </span>
            </div>
          );
        })}
      </div>
      {/* H-P1-67: coarse portrait gets one labelled card per series. */}
      <ul className="ipad-portrait-show w-full flex-col gap-2" aria-label="Series adjustments">
        {visible.map((name) => {
          const { baseMean, recMean, adj } = rowValues(name);
          return (
            <li key={name} className="rounded-[var(--radius-md)] border border-[var(--border)] bg-[var(--surface)] p-3">
              <p className="truncate font-mono text-sm text-[var(--text-primary)]" title={name}>{name}</p>
              <dl className="mt-2 grid grid-cols-3 gap-2 text-xs">
                <div className="min-w-0">
                  <dt className="text-[var(--text-muted)]">Base</dt>
                  <dd className="num text-sm text-[var(--text-secondary)]">{baseMean !== null ? fmt(baseMean) : '—'}</dd>
                </div>
                <div className="min-w-0">
                  <dt className="text-[var(--text-muted)]">Reconciled</dt>
                  <dd className="num text-sm text-[var(--accent-text)]">{recMean !== null ? fmt(recMean) : '—'}</dd>
                </div>
                <div className="min-w-0">
                  <dt className="text-[var(--text-muted)]">Adjustment</dt>
                  <dd className={clsx('num text-sm font-medium', adj > 0.01 ? 'text-[var(--warning-text)]' : 'text-[var(--text-muted)]')}>
                    {fmt(adj)}
                  </dd>
                </div>
              </dl>
            </li>
          );
        })}
      </ul>
      {series.length > 8 && (
        <button
          className="shell-hit w-full text-xs text-[var(--text-muted)] hover:text-[var(--text-secondary)] py-1 flex items-center justify-center gap-1"
          onClick={() => setExpanded((e) => !e)}
        >
          {expanded ? (
            <><ChevronDown className="w-3 h-3" /> Show less</>
          ) : (
            <><ChevronRight className="w-3 h-3" /> Show {series.length - 8} more series</>
          )}
        </button>
      )}
    </div>
  );
}

// ─── Config section ───────────────────────────────────────────────────────────

interface HierarchyConfig {
  workflowId: string;
  groupColumns: string;   // comma-separated user input
  totalName: string;
}

function parseGroupCols(raw: string): string[] {
  return raw.split(',').map((s) => s.trim()).filter(Boolean);
}

/**
 * Derive a sensible default for the "group columns" input. Prefers the group
 * schema detected on the result being reconciled (`groupColumns`, populated by
 * the backend for nested/grouped runs), falling back to the single grouping
 * column the user configured in the workflow store (`dataConfig.groupColumn`).
 * Returns a comma-separated string (the input's wire format) or '' when the run
 * is flat / no grouping is configured — callers must not clobber user edits.
 */
function deriveGroupColumns(
  result: WorkflowResult | undefined,
  configuredGroupColumn: string | null,
): string {
  const fromResult = result?.groupColumns?.filter((c) => c.trim());
  if (fromResult && fromResult.length > 0) return fromResult.join(',');
  if (configuredGroupColumn && configuredGroupColumn.trim()) return configuredGroupColumn.trim();
  return '';
}

/**
 * Derive a sensible default for the "total series name" input: "Total <outcome>"
 * when an outcome column is configured (e.g. "Total sales"), otherwise plain
 * "Total". This names the top-level series the bottom-level groups roll up to.
 */
function deriveTotalName(outcomeColumn: string | null): string {
  return outcomeColumn && outcomeColumn.trim() ? `Total ${outcomeColumn.trim()}` : 'Total';
}

// ─── Main component ───────────────────────────────────────────────────────────

type ActiveView = 'coherence' | 'reconcile' | 'compare';

export function ReconcilePanel() {
  const { results } = useResultsStore();
  // Grouping config the user set up at data-config time, used to pre-fill the
  // hierarchy inputs so they don't have to retype what the run already knows.
  const groupColumn = useWorkflowStore((s) => s.dataConfig.groupColumn);
  const outcomeColumn = useWorkflowStore((s) => s.dataConfig.outcomeColumn);

  // Show all runs with a backend job ID (reconciliation requires server-side results)
  const nestedResults = results.filter((r) => !!r.jobId);

  const initialWorkflowId = nestedResults[0]?.jobId ?? '';
  const initialResult = nestedResults[0];
  const [config, setConfig] = useState<HierarchyConfig>({
    workflowId: initialWorkflowId,
    // Seed from the run's detected hierarchy / configured grouping column rather
    // than a hardcoded placeholder; empty when the run is flat (input stays
    // editable and shows its placeholder).
    groupColumns: deriveGroupColumns(initialResult, groupColumn),
    totalName: deriveTotalName(outcomeColumn),
  });
  const [activeView, setActiveView] = useState<ActiveView>('coherence');
  const [selectedMethod, setSelectedMethod] = useState('bottom_up');

  // Results
  const [coherenceResult, setCoherenceResult] = useState<CoherenceResult | null>(null);
  const [reconcileResult, setReconcileResult] = useState<ReconcileResult | null>(null);
  const [compareResult, setCompareResult] = useState<CompareReconcileResult | null>(null);
  const [methods, setMethods] = useState<ReconcileMethodInfo[]>([]);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  // BR3: load available methods after mount. Previously this used the
  // `useState(initializer)` form, whose initializer runs DURING render and
  // fired an async fetch whose `.then(setMethods)` could resolve before the
  // (lazy-loaded) tab finished mounting — producing React's "Can't perform a
  // React state update on a component that hasn't mounted yet. This indicates a
  // side-effect in your render function..." warning. Moving the fetch into a
  // mount effect with a cancellation guard removes the render-phase side effect
  // and the post-unmount setState.
  useEffect(() => {
    let cancelled = false;
    getReconcileMethods()
      .then((m) => {
        if (!cancelled) setMethods(m);
      })
      .catch(() => {
        /* methods are optional; the picker falls back to defaults */
      });
    return () => {
      cancelled = true;
    };
  }, []);

  // Autopopulate the hierarchy inputs from the selected run's grouping config,
  // but never clobber a value the user has typed: only fill a field that is
  // still empty/unset. Re-runs when the picked workflow changes so switching to
  // a run with a detected hierarchy fills the (still-empty) group-columns field.
  const selectedResult = nestedResults.find((r) => r.jobId === config.workflowId);
  useEffect(() => {
    const derivedGroups = deriveGroupColumns(selectedResult, groupColumn);
    setConfig((c) => {
      const next: Partial<HierarchyConfig> = {};
      if (!c.groupColumns.trim() && derivedGroups) next.groupColumns = derivedGroups;
      if (!c.totalName.trim()) next.totalName = deriveTotalName(outcomeColumn);
      return Object.keys(next).length > 0 ? { ...c, ...next } : c;
    });
  }, [selectedResult, groupColumn, outcomeColumn]);

  // A setting typed by the analyst describes a different question, so what is
  // on screen for the old settings is dropped with it.
  const editConfig = (patch: Partial<HierarchyConfig>) => {
    setConfig((c) => ({ ...c, ...patch }));
    setCoherenceResult(null);
    setReconcileResult(null);
    setCompareResult(null);
    setError(null);
  };

  const groupCols = parseGroupCols(config.groupColumns);
  const ready = config.workflowId && groupCols.length > 0;

  const handleRun = useCallback(async () => {
    if (!ready) return;
    setLoading(true);
    setError(null);

    try {
      if (activeView === 'coherence') {
        const r = await checkCoherence(config.workflowId, {
          group_columns: config.groupColumns,
          total_name: config.totalName,
        });
        setCoherenceResult(r);
        setReconcileResult(null);
        setCompareResult(null);
      } else if (activeView === 'reconcile') {
        const r = await runReconciliation({
          workflow_id: config.workflowId,
          hierarchy_spec: { group_columns: groupCols, total_name: config.totalName },
          method: selectedMethod,
        });
        setReconcileResult(r);
        setCoherenceResult(null);
        setCompareResult(null);
      } else {
        const methodNames = methods.length > 0 ? methods.map((m) => m.name) : ['bottom_up', 'top_down', 'mint_ols'];
        const r = await compareReconciliation({
          workflow_id: config.workflowId,
          hierarchy_spec: { group_columns: groupCols, total_name: config.totalName },
          methods: methodNames,
        });
        setCompareResult(r);
        setCoherenceResult(null);
        setReconcileResult(null);
        // Compare Methods is hidden when no method moved a series.
        if (isNoOpComparison(r)) setActiveView('reconcile');
      }
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Request failed');
    } finally {
      setLoading(false);
    }
  }, [ready, activeView, config, groupCols, selectedMethod, methods]);

  // ── Empty state ────────────────────────────────────────────────────────────
  if (nestedResults.length === 0) {
    return (
      <EmptyState
        icon={GitMerge}
        title="No workflow results"
        description="Run a nested or global workflow to produce per-group forecasts, then return here to check coherence and reconcile."
      />
    );
  }

  // L3: the upper levels are the sum of the group forecasts, so a result can
  // come back with every adjustment at zero. Say why, and stop offering a
  // comparison of methods that cannot differ from it.
  const nothingToReconcile =
    (reconcileResult !== null && isNoOpReconciliation(reconcileResult)) ||
    (compareResult !== null && isNoOpComparison(compareResult));
  const allViews: Array<{ id: ActiveView; label: string; icon: React.ReactNode }> = [
    { id: 'coherence', label: 'Check Coherence', icon: <ShieldCheck className="w-4 h-4" /> },
    { id: 'reconcile', label: 'Reconcile', icon: <GitMerge className="w-4 h-4" /> },
    { id: 'compare', label: 'Compare Methods', icon: <ArrowRightLeft className="w-4 h-4" /> },
  ];
  const views = nothingToReconcile ? allViews.filter((v) => v.id !== 'compare') : allViews;
  // U29: the settings keep the full width until there is output to show beside them.
  const hasOutput = Boolean(error || coherenceResult || reconcileResult || compareResult);
  const layout = reconcileLayout(hasOutput);

  return (
    <div className="ipad-reconcile-root space-y-4 p-4">
      <style>{`
        /* H-P1-68: the Spatial Hub surface already pads its body, so drop the inner p-4 there. */
        [data-section] .ipad-reconcile-root { padding: 0; }
        @media (orientation: landscape) {
          .ipad-reconcile-split {
            display: grid !important;
            grid-template-columns: minmax(0, 340px) minmax(0, 1fr);
            gap: 1rem;
            align-items: start;
          }
        }
      `}</style>
      <div className={layout.wrapper} data-testid="reconcile-layout">
      <div className="min-w-0 space-y-4">
      {/* ── Config ── */}
      <Card>
        <CardHeader>
          <div className="flex items-center gap-2">
            <BarChart3 className="w-4 h-4 text-[var(--accent-text)]" />
            <h3 className="text-sm font-semibold text-[var(--text-primary)]">Hierarchy Configuration</h3>
          </div>
        </CardHeader>
        <CardContent>
          <div className={layout.fields} data-testid="reconcile-fields">
            {/* Workflow selector */}
            <div className="ipad-portrait-full space-y-1">
              <label className="text-xs font-medium text-[var(--text-secondary)]">Workflow result</label>
              <select
                aria-label="Workflow result"
                className="form-control form-hit w-full text-sm bg-[var(--bg-tertiary)] border border-[var(--border-primary)] rounded-md px-2 py-1.5 text-[var(--text-primary)] focus:outline-none focus:ring-1 focus:ring-[var(--accent-text)]"
                value={config.workflowId}
                onChange={(e) => editConfig({ workflowId: e.target.value })}
              >
                {nestedResults.map((r) => (
                  <option key={r.jobId} value={r.jobId!}>
                    {r.name}
                  </option>
                ))}
              </select>
            </div>

            {/* Group columns */}
            <div className="ipad-portrait-full space-y-1">
              <label className="text-xs font-medium text-[var(--text-secondary)]">
                Group columns <span className="text-[var(--text-muted)]">(comma-separated)</span>
              </label>
              <input
                type="text"
                aria-label="Group columns, comma-separated"
                className="form-control form-hit w-full text-sm bg-[var(--bg-tertiary)] border border-[var(--border-primary)] rounded-md px-2 py-1.5 text-[var(--text-primary)] focus:outline-none focus:ring-1 focus:ring-[var(--accent-text)]"
                placeholder="e.g. region,store"
                value={config.groupColumns}
                onChange={(e) => editConfig({ groupColumns: e.target.value })}
              />
            </div>

            {/* Total name */}
            <div className="ipad-portrait-full space-y-1">
              <label className="text-xs font-medium text-[var(--text-secondary)]">Total series name</label>
              <input
                type="text"
                aria-label="Total series name"
                className="form-control form-hit w-full text-sm bg-[var(--bg-tertiary)] border border-[var(--border-primary)] rounded-md px-2 py-1.5 text-[var(--text-primary)] focus:outline-none focus:ring-1 focus:ring-[var(--accent-text)]"
                placeholder="Total"
                value={config.totalName}
                onChange={(e) => editConfig({ totalName: e.target.value })}
              />
            </div>
          </div>
        </CardContent>
      </Card>

      {/* ── View tabs + method picker ── */}
      <div className="flex flex-wrap items-center gap-2">
        {views.map((v) => (
          <button
            key={v.id}
            onClick={() => setActiveView(v.id)}
            className={clsx(
              'shell-hit flex items-center gap-2 px-3 py-1.5 rounded-lg text-sm transition-colors',
              activeView === v.id
                ? 'bg-[color-mix(in_srgb,var(--accent-text)_20%,transparent)] text-[var(--accent-text)] border border-[color-mix(in_srgb,var(--accent-text)_30%,transparent)]'
                : 'bg-[var(--bg-tertiary)] text-[var(--text-muted)] hover:text-[var(--text-secondary)]'
            )}
          >
            {v.icon}
            {v.label}
          </button>
        ))}

        {activeView === 'reconcile' && methods.length > 0 && (
          <select
            aria-label="Reconciliation method"
            className="form-control form-hit text-sm bg-[var(--bg-tertiary)] border border-[var(--border-primary)] rounded-md px-2 py-1.5 text-[var(--text-primary)] focus:outline-none focus:ring-1 focus:ring-[var(--accent-text)]"
            value={selectedMethod}
            onChange={(e) => setSelectedMethod(e.target.value)}
          >
            {methods.map((m) => (
              <option key={m.name} value={m.name}>
                {m.name.replace(/_/g, ' ')}
              </option>
            ))}
          </select>
        )}

        <Button
          onClick={handleRun}
          disabled={!ready || loading}
          size="sm"
          className="ml-auto"
        >
          {loading ? <Loader2 className="w-4 h-4 animate-spin mr-1" /> : null}
          {activeView === 'coherence' ? 'Check' : activeView === 'compare' ? 'Compare All' : 'Reconcile'}
        </Button>
      </div>
      </div>

      {hasOutput && (
      <div className="min-w-0 space-y-4">
      {/* ── Error ── */}
      {error && (
        <div className="flex items-start gap-2 p-3 rounded-lg bg-[color-mix(in_srgb,var(--destructive)_10%,transparent)] border border-[color-mix(in_srgb,var(--destructive)_20%,transparent)] text-sm text-[var(--destructive-text)]">
          <AlertCircle className="w-4 h-4 mt-0.5 shrink-0" />
          <span>{error}</span>
        </div>
      )}

      {nothingToReconcile && (
        <div
          role="note"
          data-testid="reconcile-nothing-to-do"
          className="flex items-start gap-2 p-3 rounded-lg bg-[var(--bg-tertiary)] border border-[var(--border-primary)] text-sm text-[var(--text-secondary)]"
        >
          <Info className="w-4 h-4 mt-0.5 shrink-0 text-[var(--text-muted)]" aria-hidden />
          <span>{NOTHING_TO_RECONCILE_TEXT}</span>
        </div>
      )}

      {/* ── Coherence result ── */}
      {coherenceResult && (
        <Card>
          <CardHeader>
            <div className="flex items-center justify-between">
              <span className="text-sm font-semibold text-[var(--text-primary)]">Coherence Check</span>
              <CoherenceBadge ok={coherenceResult.is_coherent} />
            </div>
          </CardHeader>
          <CardContent>
            <div className="ipad-portrait-stack grid grid-cols-3 gap-3 mb-3">
              <Stat label="Series" value={coherenceResult.n_series} />
              <Stat label="Bottom-level" value={coherenceResult.n_bottom} />
              <Stat label="Coherence score" value={`${(coherenceResult.coherence_score * 100).toFixed(1)}%`} />
            </div>
            {coherenceResult.violations.length > 0 && (
              <div className="space-y-1">
                <p className="text-xs font-medium text-[var(--text-muted)]">Violations</p>
                {coherenceResult.violations.map((v) => (
                  <div key={v.series} className="flex items-center justify-between text-xs px-2 py-1 rounded bg-[color-mix(in_srgb,var(--destructive)_10%,transparent)]">
                    <span className="font-mono text-[var(--text-primary)]">{v.series}</span>
                    <span className="text-[var(--destructive-text)]">max Δ {fmt(v.max_discrepancy)}</span>
                  </div>
                ))}
              </div>
            )}
          </CardContent>
        </Card>
      )}

      {/* ── Single reconcile result ── */}
      {reconcileResult && (
        <Card>
          <CardHeader>
            <div className="flex items-center justify-between">
              <span className="text-sm font-semibold text-[var(--text-primary)]">
                {reconcileResult.method.replace(/_/g, ' ')}
              </span>
              <CoherenceBadge ok={reconcileResult.is_coherent} />
            </div>
          </CardHeader>
          <CardContent>
            <div className="ipad-portrait-stack grid grid-cols-3 gap-3 mb-2">
              <Stat label="Series" value={reconcileResult.n_series} />
              <Stat label="Bottom-level" value={reconcileResult.n_bottom} />
              <Stat
                label="Total adjustment"
                value={fmt(Object.values(reconcileResult.adjustment_magnitude).reduce((s, v) => s + v, 0))}
              />
            </div>
            <SeriesTable result={reconcileResult} />
          </CardContent>
        </Card>
      )}

      {/* ── Compare result ── */}
      {compareResult && (
        <div className="space-y-3">
          {/* Summary banner */}
          <Card>
            <CardContent className="pt-3">
              <div className="flex flex-wrap gap-3">
                <div className="text-xs text-[var(--text-muted)]">
                  Coherent: <span className="text-[var(--success-text)] font-medium">
                    {compareResult.summary.coherent_methods.join(', ') || 'none'}
                  </span>
                </div>
                {compareResult.summary.smallest_adjustment && (
                  <div className="text-xs text-[var(--text-muted)]">
                    Smallest adjustment: <span className="text-[var(--text-primary)] font-medium">
                      {compareResult.summary.smallest_adjustment.replace(/_/g, ' ')}
                    </span>
                  </div>
                )}
              </div>
              {compareResult.failed && Object.keys(compareResult.failed).length > 0 && (
                <ul className="mt-2 text-xs list-disc pl-4" role="status">
                  {Object.entries(compareResult.failed).map(([name, message]) => (
                    <li key={name}>{name}: {message}</li>
                  ))}
                </ul>
              )}
            </CardContent>
          </Card>

          {/* Per-method cards */}
          {compareResult.methods.map((methodName) => {
            const r = compareResult.results[methodName];
            if (!r) return null;
            const totalAdj = Object.values(r.adjustment_magnitude).reduce((s, v) => s + v, 0);
            return (
              <Card key={methodName}>
                <CardHeader>
                  <div className="flex items-center justify-between">
                    <span className="text-sm font-semibold text-[var(--text-primary)]">
                      {methodName.replace(/_/g, ' ')}
                    </span>
                    <div className="flex items-center gap-2">
                      <span className="text-xs text-[var(--text-muted)]">
                        total adj {fmt(totalAdj)}
                      </span>
                      <CoherenceBadge ok={r.is_coherent} />
                    </div>
                  </div>
                </CardHeader>
                <CardContent>
                  <SeriesTable result={r} />
                </CardContent>
              </Card>
            );
          })}
        </div>
      )}
      </div>
      )}
      </div>
    </div>
  );
}

function Stat({ label, value }: { label: string; value: string | number }) {
  return (
    <div className="ipad-portrait-full text-center p-2 rounded-lg bg-[var(--bg-secondary)]">
      <div className="text-lg font-semibold text-[var(--text-primary)]">{value}</div>
      <div className="text-xs text-[var(--text-muted)]">{label}</div>
    </div>
  );
}
