/**
 * AutoBuildButton
 * One-click AutoML training: opens a modal with preset selection,
 * column configuration, and triggers auto_ml() via the backend.
 */

import { useState, useEffect, useMemo } from 'react';
import { Sparkles, Loader2, AlertCircle } from 'lucide-react';
import { Button } from '../ui/Button';
import { Modal } from '../ui/Modal';
import { Select } from '../ui/Select';
import { Badge } from '../ui/Badge';
import { toast } from '../ui/toastStore';
import { PresetSelector, type PresetOption } from './PresetSelector';
import { API_BASE_URL, apiFetch, errorFromResponse } from '../../api/client';
import { useWorkflowStore } from '../../store/workflowStore';
import { asOfBody } from '../../services/asOf';
import { useResultsStore } from '../../store/resultsStore';
import { useNavigationStore } from '../../store/navigationStore';

interface LeaderboardEntry {
  rank?: number;
  wflow_id: string;
  metric?: string;
  value?: number;
  mean?: number;
  [key: string]: unknown;
}

interface AutoMLResponse {
  job_id: string;
  preset: string;
  n_workflows: number;
  status: string;
  leaderboard: LeaderboardEntry[];
  data_info: Record<string, unknown>;
}

export function AutoBuildButton() {
  const [isOpen, setIsOpen] = useState(false);
  const [presets, setPresets] = useState<PresetOption[]>([]);
  const [selectedPreset, setSelectedPreset] = useState<string | null>(null);
  const [outcome, setOutcome] = useState<string>('');
  const [dateColumn, setDateColumn] = useState<string>('');
  const [groupColumn, setGroupColumn] = useState<string>('');
  const [loading, setLoading] = useState(false);
  const [presetsLoading, setPresetsLoading] = useState(false);
  const [result, setResult] = useState<AutoMLResponse | null>(null);
  const [error, setError] = useState<string | null>(null);

  const { dataConfig, getAvailableColumns } = useWorkflowStore();
  const { navigateToModelComparison } = useNavigationStore();
  const columns = getAvailableColumns();

  // A-2: deterministic preset auto-recommendation from available columns.
  //   datetime column present → "time_series" ("Your data has dates")
  //   else > 25 columns       → "boosting"    ("Many columns — trees handle this well")
  //   else                    → "quick"       ("Fast first pass — refine later")
  const { recommendedPreset, recommendedRationale } = useMemo(() => {
    const hasDate =
      (dataConfig.dateColumn != null && dataConfig.dateColumn !== '') ||
      columns.some((c) => c.dtype === 'datetime64[ns]');
    if (hasDate) {
      return { recommendedPreset: 'time_series', recommendedRationale: 'Your data has dates.' };
    }
    if (columns.length > 25) {
      return {
        recommendedPreset: 'boosting',
        recommendedRationale: 'Many columns — trees handle this well.',
      };
    }
    return { recommendedPreset: 'quick', recommendedRationale: 'Fast first pass — refine later.' };
  }, [columns, dataConfig.dateColumn]);

  // Fetch presets when modal opens
  useEffect(() => {
    if (!isOpen) return;
    setPresetsLoading(true);
    apiFetch(`${API_BASE_URL}/automl/presets`)
      .then((res) => res.json())
      .then((data) => {
        const list: PresetOption[] = data.presets || [];
        setPresets(list);
        if (!selectedPreset && list.length > 0) {
          // A-2: pre-select the auto-recommended preset when it's available,
          // otherwise fall back to the first returned preset.
          const match = list.find((p) => p.name === recommendedPreset);
          setSelectedPreset(match ? match.name : list[0].name);
        }
      })
      .catch(() => {
        // Fallback presets if endpoint not available
        const fallback: PresetOption[] = [
          { name: 'quick', description: 'Fast scan with 3 models', estimated_time: '1-2 min', n_models: 3, icon: 'Zap' },
          { name: 'interpretable', description: '6 interpretable models', estimated_time: '2-4 min', n_models: 6, icon: 'Eye' },
          { name: 'full', description: 'Comprehensive 12-model comparison', estimated_time: '5-15 min', n_models: 12, icon: 'Layers' },
          { name: 'time_series', description: '7 time series models', estimated_time: '3-8 min', n_models: 7, icon: 'Clock' },
          { name: 'boosting', description: '3 gradient boosting engines', estimated_time: '2-5 min', n_models: 3, icon: 'Rocket' },
        ];
        setPresets(fallback);
        if (!selectedPreset) {
          const match = fallback.find((p) => p.name === recommendedPreset);
          setSelectedPreset(match ? match.name : 'quick');
        }
      })
      .finally(() => setPresetsLoading(false));
    // recommendedPreset intentionally not a dep: presets load once when the
    // modal opens and we only want the initial pre-selection (user can re-pick).
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [isOpen]);

  // Pre-fill outcome from store
  useEffect(() => {
    if (dataConfig.outcomeColumn && !outcome) {
      setOutcome(dataConfig.outcomeColumn);
    }
    if (dataConfig.dateColumn && !dateColumn) {
      setDateColumn(dataConfig.dateColumn);
    }
    if (dataConfig.groupColumn && !groupColumn) {
      setGroupColumn(dataConfig.groupColumn);
    }
    // Prefill once from the store when the modal opens; the setters guard against
    // clobbering a value the user has already changed, so the local fields are
    // intentionally not deps.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [dataConfig, isOpen]);

  const handleBuild = async () => {
    if (!selectedPreset || !outcome) return;

    setLoading(true);
    setError(null);
    setResult(null);

    try {
      const stored = useWorkflowStore.getState().dataConfig;
      if (!stored.selectedFileId) {
        throw new Error('Load a dataset on the Data tab before running Auto Build.');
      }
      const snapshot = asOfBody(stored.asOf, dateColumn, groupColumn);
      const response = await apiFetch(`${API_BASE_URL}/automl/build`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          file_id: stored.selectedFileId,
          preset: selectedPreset,
          outcome,
          date_column: dateColumn || null,
          group_column: groupColumn || null,
          ...(snapshot ? { as_of: snapshot.as_of } : {}),
        }),
      });

      if (!response.ok) {
        throw await errorFromResponse(response, { fallback: 'AutoML request failed' });
      }

      const data: AutoMLResponse = await response.json();
      setResult(data);
      toast.success(`AutoML complete: ${data.n_workflows} workflows evaluated`);
    } catch (e) {
      const msg = e instanceof Error ? e.message : 'Unknown error';
      setError(msg);
      toast.error(`AutoML failed: ${msg}`);
    } finally {
      setLoading(false);
    }
  };

  const handleViewResults = async () => {
    // Fetch the full results from the backend and add them to the results store
    // so the dashboard tabs can display them.
    if (result?.job_id) {
      try {
        const { addResult } = useResultsStore.getState();

        // Import aggregateModelStats (standalone function, not part of store state)
        const { aggregateModelStats: aggFn } = await import('../../store/resultsStore');

        const [outputsResp, coefficients, stats] = await Promise.all([
          apiFetch(`${API_BASE_URL}/results/${result.job_id}/outputs?limit=500000`)
            .then((r) => { if (!r.ok) throw new Error(`${r.status}`); return r.json(); }),
          apiFetch(`${API_BASE_URL}/results/${result.job_id}/coefficients`)
            .then((r) => { if (!r.ok) throw new Error(`${r.status}`); return r.json(); }),
          apiFetch(`${API_BASE_URL}/results/${result.job_id}/stats`)
            .then((r) => { if (!r.ok) throw new Error(`${r.status}`); return r.json(); }),
        ]);

        const outputs = (outputsResp.data || outputsResp || []) as Array<Record<string, unknown>>;

        // Map to typed arrays matching the store's expected format
        const mappedOutputs = (outputs as unknown[]).map((o: unknown) => {
          const row = o as Record<string, unknown>;
          return {
            ...row,
            split: (row.split as string) || 'test',
            actuals: (row.actuals as number) || 0,
            fitted: (row.fitted as number) || 0,
            residuals: (row.residuals as number) || 0,
            model: (row.model as string) || '',
            model_id: (row.model_id as string) || '',
            wflow_id: (row.wflow_id as string) || '',
          };
        });
        const mappedCoefs = (coefficients as unknown[]).map((c: unknown) => {
          const row = c as Record<string, unknown>;
          return {
            ...row,
            coefficient: (row.estimate as number) ?? (row.coefficient as number) ?? 0,
          };
        });
        const mappedStats = (stats as unknown[]).map((s: unknown) => {
          const row = s as Record<string, unknown>;
          return { ...row };
        });

        // Build model stats using the store's aggregation
        // eslint-disable-next-line @typescript-eslint/no-explicit-any
        const modelStats = aggFn(mappedOutputs as any, mappedStats as any, mappedCoefs as any);

        // Build filter options from both outputs and stats
        // (AutoML may produce stats without outputs when there are no raw predictions)
        const workflows = [...new Set(mappedOutputs.map((o) => o.wflow_id as string))];
        const models = [...new Set(mappedOutputs.map((o) => o.model as string))];
        const statWorkflows = [...new Set(mappedStats.map((s) => (s as Record<string, unknown>).wflow_id as string).filter(Boolean))];
        const statModels = [...new Set(mappedStats.map((s) => (s as Record<string, unknown>).model as string).filter(Boolean))];

        addResult({
          id: result.job_id,
          name: `AutoML (${result.preset}) - ${new Date().toLocaleString()}`,
          timestamp: new Date(),
          outputs: mappedOutputs as never[],
          coefficients: mappedCoefs as never[],
          stats: mappedStats as never[],
          modelStats,
          config: {
            cvFolds: 5,
            tuningMethod: 'automl',
            metrics: ['rmse', 'rsq', 'mae'],
          },
          filterOptions: {
            workflows: [...new Set([...workflows, ...statWorkflows])],
            groups: [],
            models: [...new Set([...models, ...statModels])],
            modelTypes: [],
            modelGroups: [],
            splits: [...new Set(mappedOutputs.map((o) => o.split as string))],
            years: [],
            months: [],
          },
        });
      } catch (e) {
        // Silently handle errors - the leaderboard is still shown in the modal
        const errMsg = e instanceof Error ? e.message : 'Unknown error';
        console.warn('Could not load AutoML results into dashboard:', errMsg);
      }
    }

    setIsOpen(false);
    navigateToModelComparison();
  };

  const handleClose = () => {
    if (!loading) {
      setIsOpen(false);
      setResult(null);
      setError(null);
    }
  };

  const numericColumns = columns.filter(
    (c) => c.dtype !== 'datetime64[ns]' && c.dtype !== 'object' && c.dtype !== 'category'
  );
  const allColumns = columns;

  return (
    <>
      <Button
        variant="primary"
        size="md"
        onClick={() => setIsOpen(true)}
        aria-label="Open AutoML one-click training"
      >
        <Sparkles className="w-4 h-4 mr-2" />
        Auto-Build
      </Button>

      <Modal
        isOpen={isOpen}
        onClose={handleClose}
        title="Auto-Build"
        size="lg"
      >
        <div className="space-y-6">
          {/* Result View */}
          {result ? (
            <div className="space-y-4">
              <p className="text-sm font-semibold text-[var(--on-surface)]">
                <span className="tabular-nums">{result.n_workflows}</span> workflows evaluated with
                the "{result.preset}" preset
              </p>

              {/* Leaderboard */}
              <div className="overflow-x-auto">
                <table className="w-full text-sm">
                  <thead>
                    <tr className="border-b border-[var(--border)]">
                      <th className="text-left py-2 px-3 text-[var(--on-surface-muted)]">Rank</th>
                      <th className="text-left py-2 px-3 text-[var(--on-surface-muted)]">Workflow</th>
                      <th className="text-left py-2 px-3 text-[var(--on-surface-muted)]">Metric</th>
                      <th className="text-right py-2 px-3 text-[var(--on-surface-muted)]">Score</th>
                    </tr>
                  </thead>
                  <tbody>
                    {result.leaderboard.slice(0, 10).map((entry, i) => (
                      <tr
                        key={entry.wflow_id || i}
                        className={`border-b border-[var(--border)] ${i === 0 ? 'bg-[var(--state-hover)]' : ''}`}
                      >
                        <td className="py-2 px-3">
                          {i === 0 ? (
                            <Badge variant="success" size="sm">1st</Badge>
                          ) : (
                            <span className="text-[var(--on-surface-muted)] tabular-nums">{i + 1}</span>
                          )}
                        </td>
                        <td className="py-2 px-3 font-mono text-xs text-[var(--on-surface)]">
                          {entry.wflow_id}
                        </td>
                        <td className="py-2 px-3 text-[var(--on-surface-muted)]">
                          {entry.metric || 'rmse'}
                        </td>
                        <td className="py-2 px-3 text-right font-mono text-[var(--on-surface)] tabular-nums">
                          {typeof (entry.value ?? entry.mean) === 'number'
                            ? (entry.value ?? entry.mean as number).toFixed(4)
                            : 'N/A'}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>

              <div className="flex justify-end gap-3 pt-2">
                <Button variant="ghost" size="sm" onClick={handleClose}>
                  Close
                </Button>
                <Button variant="primary" size="sm" onClick={handleViewResults}>
                  Open results &rarr;
                </Button>
              </div>
            </div>
          ) : (
            <>
              {/* Preset Selection */}
              <div>
                <label className="text-sm font-medium text-[var(--on-surface)] mb-2 block">
                  How thorough should the search be?
                </label>
                {presetsLoading ? (
                  <div className="flex items-center gap-2 text-[var(--on-surface-muted)] py-4">
                    <Loader2 className="w-4 h-4 animate-spin" />
                    Loading presets...
                  </div>
                ) : (
                  <PresetSelector
                    presets={presets}
                    selected={selectedPreset}
                    onSelect={setSelectedPreset}
                    loading={loading}
                    recommended={recommendedPreset}
                    recommendedRationale={recommendedRationale}
                  />
                )}
              </div>

              {/* Column Configuration */}
              <div className="grid grid-cols-1 sm:grid-cols-3 gap-4">
                <div>
                  <label className="text-xs text-[var(--on-surface-muted)] mb-1 block">
                    What do you want to predict? <span className="text-[var(--destructive-text)]">*</span>
                  </label>
                  <Select
                    value={outcome}
                    onChange={(v) => setOutcome(v)}
                    options={[
                      { value: '', label: 'Select a column...' },
                      ...numericColumns.map((c) => ({
                        value: c.name,
                        label: `${c.name} (${c.dtype})`,
                      })),
                    ]}
                    aria-label="What do you want to predict?"
                    aria-required="true"
                  />
                </div>

                <div>
                  <label className="text-xs text-[var(--on-surface-muted)] mb-1 block">
                    Time column (optional)
                  </label>
                  <Select
                    value={dateColumn}
                    onChange={(v) => setDateColumn(v)}
                    options={[
                      { value: '', label: 'Auto-detect' },
                      ...allColumns.map((c) => ({
                        value: c.name,
                        label: `${c.name} (${c.dtype})`,
                      })),
                    ]}
                    aria-label="Time column"
                  />
                </div>

                <div>
                  <label className="text-xs text-[var(--on-surface-muted)] mb-1 block">
                    Split by group? (optional)
                  </label>
                  <Select
                    value={groupColumn}
                    onChange={(v) => setGroupColumn(v)}
                    options={[
                      { value: '', label: 'None' },
                      ...allColumns.map((c) => ({
                        value: c.name,
                        label: `${c.name} (${c.dtype})`,
                      })),
                    ]}
                    aria-label="Split by group"
                  />
                </div>
              </div>

              {/* Error Display */}
              {error && (
                <div className="flex items-start gap-2 p-3 rounded-lg bg-[var(--surface-2)] border border-[var(--destructive)] text-[var(--destructive-text)] text-sm">
                  <AlertCircle className="w-4 h-4 mt-0.5 flex-shrink-0" />
                  <span>{error}</span>
                </div>
              )}

              {/* Action Buttons */}
              <div className="flex justify-end gap-3 pt-2">
                <Button variant="ghost" size="sm" onClick={handleClose} disabled={loading}>
                  Cancel
                </Button>
                <Button
                  variant="primary"
                  size="sm"
                  onClick={handleBuild}
                  disabled={loading || !selectedPreset || !outcome}
                >
                  {loading ? (
                    <>
                      <Loader2 className="w-4 h-4 mr-2 animate-spin" />
                      Running...
                    </>
                  ) : (
                    <>
                      <Sparkles className="w-4 h-4 mr-2" />
                      Run AutoML
                    </>
                  )}
                </Button>
              </div>

              {/* Loading progress indicator */}
              {loading && (
                <div className="text-center py-4">
                  <div className="inline-flex items-center gap-3 px-4 py-3 rounded-lg bg-[var(--surface-2)] border border-[var(--border)]">
                    <Loader2 className="w-5 h-5 animate-spin text-[var(--primary)]" />
                    <div className="text-left">
                      <p className="text-sm font-medium text-[var(--on-surface)]">
                        Running AutoML ({selectedPreset} preset)
                      </p>
                      <p className="text-xs text-[var(--on-surface-muted)]">
                        Evaluating models with cross-validation...
                      </p>
                    </div>
                  </div>
                </div>
              )}
            </>
          )}
        </div>
      </Modal>
    </>
  );
}
