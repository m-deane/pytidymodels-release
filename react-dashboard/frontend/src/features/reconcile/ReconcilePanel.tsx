/**
 * Reconcile Panel - Hierarchical time series reconciliation
 * Allows selecting reconciliation methods, group columns, and displays coherence results
 */

import { useState, useCallback } from 'react';
import { CheckCircle, XCircle, Loader2, X, Plus, Layers, BarChart3, AlertCircle } from 'lucide-react';
import { Card, CardHeader, CardContent } from '../../components/ui/Card';
import { Button } from '../../components/ui/Button';
import { useResultsStore } from '../../store/resultsStore';
import { runReconciliation, compareReconciliation } from '../../api/reconcile';
import type { ReconcileResult, CompareReconcileResult } from '../../types';
import type { ReconcileMethod } from '../../types/modelResults';

const RECONCILE_METHODS: Array<{ value: ReconcileMethod; label: string; description: string }> = [
  { value: 'BottomUp', label: 'Bottom-Up', description: 'Aggregate bottom-level forecasts upward' },
  { value: 'TopDown', label: 'Top-Down', description: 'Disaggregate top-level forecasts downward' },
  { value: 'MinTrace_ols', label: 'MinTrace (OLS)', description: 'Minimum trace with ordinary least squares' },
  { value: 'MinTrace_wls', label: 'MinTrace (WLS)', description: 'Minimum trace with weighted least squares' },
  { value: 'OptimalCombination', label: 'Optimal Combination', description: 'Optimal linear combination of forecasts' },
];

export default function ReconcilePanel() {
  const { getActiveResult } = useResultsStore();
  const activeResult = getActiveResult();
  const jobId = activeResult?.jobId;

  // Configuration state
  const [selectedMethod, setSelectedMethod] = useState<ReconcileMethod>('MinTrace_ols');
  const [groupColumns, setGroupColumns] = useState<string[]>([]);
  const [newColumnInput, setNewColumnInput] = useState('');

  // Results state
  const [reconcileResult, setReconcileResult] = useState<ReconcileResult | null>(null);
  const [comparisonResult, setComparisonResult] = useState<CompareReconcileResult | null>(null);
  const [loading, setLoading] = useState(false);
  const [comparing, setComparing] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const addGroupColumn = useCallback(() => {
    const col = newColumnInput.trim();
    if (col && !groupColumns.includes(col)) {
      setGroupColumns(prev => [...prev, col]);
      setNewColumnInput('');
    }
  }, [newColumnInput, groupColumns]);

  const removeGroupColumn = useCallback((col: string) => {
    setGroupColumns(prev => prev.filter(c => c !== col));
  }, []);

  const handleKeyDown = useCallback((e: React.KeyboardEvent) => {
    if (e.key === 'Enter') {
      e.preventDefault();
      addGroupColumn();
    }
  }, [addGroupColumn]);

  const handleRunReconcile = useCallback(async () => {
    if (!jobId || groupColumns.length === 0) return;
    setLoading(true);
    setError(null);
    setReconcileResult(null);
    setComparisonResult(null);

    try {
      const result = await runReconciliation({
        workflow_id: jobId,
        hierarchy_spec: { group_columns: groupColumns },
        method: selectedMethod,
      });
      setReconcileResult(result);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Reconciliation failed');
    } finally {
      setLoading(false);
    }
  }, [jobId, groupColumns, selectedMethod]);

  const handleCompareAll = useCallback(async () => {
    if (!jobId || groupColumns.length === 0) return;
    setComparing(true);
    setError(null);
    setComparisonResult(null);

    try {
      const result = await compareReconciliation({
        workflow_id: jobId,
        hierarchy_spec: { group_columns: groupColumns },
        methods: RECONCILE_METHODS.map(m => m.value),
      });
      setComparisonResult(result);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Comparison failed');
    } finally {
      setComparing(false);
    }
  }, [jobId, groupColumns]);

  const isDisabled = !jobId;

  return (
    <div className="space-y-4">
      {/* Header */}
      <div className="flex items-center gap-2">
        <Layers className="w-5 h-5 text-[var(--accent-text)]" />
        <h3 className="text-lg font-semibold text-[var(--text-primary)]">Hierarchical Reconciliation</h3>
      </div>

      {isDisabled && (
        <div className="flex items-center gap-2 p-3 rounded-lg bg-[color-mix(in_srgb,var(--warning)_10%,transparent)] text-[var(--warning-text)] text-sm">
          <AlertCircle className="w-4 h-4 flex-shrink-0" />
          <span>Run a workflow first to enable reconciliation.</span>
        </div>
      )}

      <div className="grid grid-cols-1 lg:grid-cols-3 gap-4">
        {/* Configuration Panel */}
        <Card>
          <CardHeader>
            <h4 className="text-sm font-semibold text-[var(--text-primary)]">Configuration</h4>
          </CardHeader>
          <CardContent className="p-4 space-y-4">
            {/* Method Selection */}
            <div className="space-y-2">
              <label className="text-xs font-medium text-[var(--text-muted)]">Method</label>
              <div className="space-y-1.5">
                {RECONCILE_METHODS.map(method => (
                  <label
                    key={method.value}
                    className={`flex items-start gap-2 p-2 rounded-lg cursor-pointer transition-colors ${
                      selectedMethod === method.value
                        ? 'bg-[color-mix(in_srgb,var(--accent-text)_10%,transparent)] border border-[color-mix(in_srgb,var(--accent-text)_30%,transparent)]'
                        : 'bg-[var(--bg-tertiary)] hover:bg-[var(--bg-hover)] border border-transparent'
                    }`}
                  >
                    <input
                      type="radio"
                      name="reconcile-method"
                      value={method.value}
                      checked={selectedMethod === method.value}
                      onChange={() => setSelectedMethod(method.value)}
                      disabled={isDisabled}
                      className="mt-0.5 accent-[var(--primary)]"
                    />
                    <div>
                      <div className="text-sm font-medium text-[var(--text-primary)]">{method.label}</div>
                      <div className="text-xs text-[var(--text-muted)]">{method.description}</div>
                    </div>
                  </label>
                ))}
              </div>
            </div>

            {/* Group Columns */}
            <div className="space-y-2">
              <label className="text-xs font-medium text-[var(--text-muted)]">Group Columns</label>
              <div className="flex gap-1.5">
                <input
                  type="text"
                  value={newColumnInput}
                  onChange={e => setNewColumnInput(e.target.value)}
                  onKeyDown={handleKeyDown}
                  placeholder="Column name"
                  disabled={isDisabled}
                  className="flex-1 px-2 py-1.5 text-sm rounded-lg border border-[var(--border-primary)] bg-[var(--bg-primary)] text-[var(--text-primary)] placeholder:text-[var(--text-muted)] focus:outline-none focus:ring-1 focus:ring-[var(--accent-text)]"
                />
                <Button
                  variant="outline"
                  size="sm"
                  onClick={addGroupColumn}
                  disabled={isDisabled || !newColumnInput.trim()}
                >
                  <Plus className="w-4 h-4" />
                </Button>
              </div>
              {groupColumns.length > 0 && (
                <div className="flex flex-wrap gap-1.5">
                  {groupColumns.map(col => (
                    <span
                      key={col}
                      className="inline-flex items-center gap-1 px-2 py-1 text-xs rounded-full bg-[color-mix(in_srgb,var(--accent-text)_10%,transparent)] text-[var(--accent-text)]"
                    >
                      {col}
                      <button
                        onClick={() => removeGroupColumn(col)}
                        className="hover:text-[var(--destructive-text)] transition-colors"
                      >
                        <X className="w-3 h-3" />
                      </button>
                    </span>
                  ))}
                </div>
              )}
              {groupColumns.length === 0 && (
                <p className="text-xs text-[var(--text-muted)]">
                  Type a column name and press Enter to add.
                </p>
              )}
            </div>

            {/* Action Buttons */}
            <div className="space-y-2 pt-2">
              <Button
                onClick={handleRunReconcile}
                disabled={isDisabled || groupColumns.length === 0 || loading}
                className="w-full"
              >
                {loading ? (
                  <>
                    <Loader2 className="w-4 h-4 mr-2 animate-spin" />
                    Running...
                  </>
                ) : (
                  'Run Reconcile'
                )}
              </Button>
              <Button
                variant="outline"
                onClick={handleCompareAll}
                disabled={isDisabled || groupColumns.length === 0 || comparing}
                className="w-full"
              >
                {comparing ? (
                  <>
                    <Loader2 className="w-4 h-4 mr-2 animate-spin" />
                    Comparing...
                  </>
                ) : (
                  <>
                    <BarChart3 className="w-4 h-4 mr-2" />
                    Compare All Methods
                  </>
                )}
              </Button>
            </div>
          </CardContent>
        </Card>

        {/* Results Panel */}
        <div className="lg:col-span-2 space-y-4">
          {error && (
            <div className="flex items-center gap-2 p-3 rounded-lg bg-[color-mix(in_srgb,var(--destructive)_10%,transparent)] text-[var(--destructive-text)] text-sm">
              <XCircle className="w-4 h-4 flex-shrink-0" />
              <span>{error}</span>
            </div>
          )}

          {/* Single Method Result */}
          {reconcileResult && (
            <Card>
              <CardHeader>
                <h4 className="text-sm font-semibold text-[var(--text-primary)]">Reconciliation Results</h4>
              </CardHeader>
              <CardContent className="p-4 space-y-4">
                {/* Coherence Status */}
                <div className="grid grid-cols-2 gap-3">
                  <div className="flex items-center gap-2 p-3 rounded-lg bg-[var(--bg-tertiary)]">
                    <span className="text-xs text-[var(--text-muted)]">Coherent:</span>
                    {reconcileResult.is_coherent ? (
                      <CheckCircle className="w-4 h-4 text-[var(--success)]" />
                    ) : (
                      <XCircle className="w-4 h-4 text-[var(--destructive)]" />
                    )}
                    <span className="text-sm font-medium text-[var(--text-primary)]">
                      {reconcileResult.is_coherent ? 'Yes' : 'No'}
                    </span>
                  </div>
                  <div className="flex items-center gap-2 p-3 rounded-lg bg-[var(--bg-tertiary)]">
                    <span className="text-xs text-[var(--text-muted)]">Method:</span>
                    <span className="text-sm font-medium text-[var(--text-primary)]">{reconcileResult.method}</span>
                  </div>
                </div>

                {/* Summary Stats */}
                <div className="grid grid-cols-3 gap-3">
                  <div className="p-3 rounded-lg bg-[var(--bg-tertiary)] text-center">
                    <div className="text-xs text-[var(--text-muted)]">Coherence Score</div>
                    <div className="text-lg font-semibold text-[var(--text-primary)]">
                      {reconcileResult.coherence_score?.toFixed(4) ?? '-'}
                    </div>
                  </div>
                  <div className="p-3 rounded-lg bg-[var(--bg-tertiary)] text-center">
                    <div className="text-xs text-[var(--text-muted)]">Total Series</div>
                    <div className="text-lg font-semibold text-[var(--text-primary)]">
                      {reconcileResult.n_series ?? '-'}
                    </div>
                  </div>
                  <div className="p-3 rounded-lg bg-[var(--bg-tertiary)] text-center">
                    <div className="text-xs text-[var(--text-muted)]">Bottom Series</div>
                    <div className="text-lg font-semibold text-[var(--text-primary)]">
                      {reconcileResult.n_bottom ?? '-'}
                    </div>
                  </div>
                </div>

                {/* Adjustment Magnitude Table */}
                {reconcileResult.adjustment_magnitude && Object.keys(reconcileResult.adjustment_magnitude).length > 0 && (
                  <div>
                    <h5 className="text-xs font-medium text-[var(--text-muted)] mb-2">Adjustment Magnitude</h5>
                    <div className="overflow-x-auto max-h-64 overflow-y-auto">
                      <table className="w-full text-sm">
                        <thead>
                          <tr className="border-b border-[var(--border-primary)]">
                            <th className="text-left py-2 px-3 text-xs font-medium text-[var(--text-muted)]">Series</th>
                            <th className="text-right py-2 px-3 text-xs font-medium text-[var(--text-muted)]">Adjustment</th>
                          </tr>
                        </thead>
                        <tbody>
                          {Object.entries(reconcileResult.adjustment_magnitude)
                            .sort(([, a], [, b]) => Math.abs(b) - Math.abs(a))
                            .slice(0, 50)
                            .map(([series, adj]) => (
                              <tr key={series} className="border-b border-[var(--border-primary)] last:border-0">
                                <td className="py-1.5 px-3 text-[var(--text-primary)]">{series}</td>
                                <td className="py-1.5 px-3 text-right font-mono text-[var(--text-secondary)]">
                                  {typeof adj === 'number' ? adj.toFixed(4) : '-'}
                                </td>
                              </tr>
                            ))}
                        </tbody>
                      </table>
                    </div>
                  </div>
                )}
              </CardContent>
            </Card>
          )}

          {/* Comparison Results */}
          {comparisonResult && (
            <Card>
              <CardHeader>
                <h4 className="text-sm font-semibold text-[var(--text-primary)]">Method Comparison</h4>
              </CardHeader>
              <CardContent className="p-4">
                <div className="overflow-x-auto">
                  <table className="w-full text-sm">
                    <thead>
                      <tr className="border-b border-[var(--border-primary)]">
                        <th className="text-left py-2 px-3 text-xs font-medium text-[var(--text-muted)]">Method</th>
                        <th className="text-center py-2 px-3 text-xs font-medium text-[var(--text-muted)]">Coherent</th>
                        <th className="text-right py-2 px-3 text-xs font-medium text-[var(--text-muted)]">Coherence Score</th>
                        <th className="text-right py-2 px-3 text-xs font-medium text-[var(--text-muted)]">Total Adjustment</th>
                      </tr>
                    </thead>
                    <tbody>
                      {comparisonResult.methods.map(method => {
                        const result = comparisonResult.results[method];
                        if (!result) return null;
                        const totalAdj = comparisonResult.summary?.total_adjustment?.[method];
                        return (
                          <tr key={method} className="border-b border-[var(--border-primary)] last:border-0">
                            <td className="py-2 px-3 font-medium text-[var(--text-primary)]">
                              {RECONCILE_METHODS.find(m => m.value === method)?.label ?? method}
                            </td>
                            <td className="py-2 px-3 text-center">
                              {result.is_coherent ? (
                                <CheckCircle className="w-4 h-4 text-[var(--success)] inline-block" />
                              ) : (
                                <XCircle className="w-4 h-4 text-[var(--destructive)] inline-block" />
                              )}
                            </td>
                            <td className="py-2 px-3 text-right font-mono text-[var(--text-secondary)]">
                              {result.coherence_score?.toFixed(4) ?? '-'}
                            </td>
                            <td className="py-2 px-3 text-right font-mono text-[var(--text-secondary)]">
                              {typeof totalAdj === 'number' ? totalAdj.toFixed(4) : '-'}
                            </td>
                          </tr>
                        );
                      })}
                    </tbody>
                  </table>
                </div>

                {/* Summary */}
                {comparisonResult.summary && (
                  <div className="mt-3 p-3 rounded-lg bg-[var(--bg-tertiary)] text-xs text-[var(--text-muted)] space-y-1">
                    {comparisonResult.summary.smallest_adjustment && (
                      <p>Smallest adjustment: <span className="font-medium text-[var(--success-text)]">{comparisonResult.summary.smallest_adjustment}</span></p>
                    )}
                    {comparisonResult.summary.coherent_methods && (
                      <p>Coherent methods: {comparisonResult.summary.coherent_methods.join(', ') || 'None'}</p>
                    )}
                  </div>
                )}
              </CardContent>
            </Card>
          )}

          {/* Empty State */}
          {!reconcileResult && !comparisonResult && !error && !loading && !comparing && (
            <Card>
              <CardContent className="p-8">
                <div className="flex flex-col items-center justify-center text-center text-[var(--text-muted)]">
                  <Layers className="w-12 h-12 mb-4 opacity-30" />
                  <p className="text-sm font-medium mb-1">No reconciliation results yet</p>
                  <p className="text-xs max-w-sm">
                    Select a method and add group columns, then click "Run Reconcile" to make
                    hierarchical forecasts coherent across aggregation levels.
                  </p>
                </div>
              </CardContent>
            </Card>
          )}
        </div>
      </div>
    </div>
  );
}
