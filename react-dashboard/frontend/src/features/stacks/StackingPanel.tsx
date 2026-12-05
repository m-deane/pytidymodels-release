/**
 * StackingPanel - Model stacking / ensemble creation
 *
 * Blends the run's fitted workflows through POST /api/stacks/ensemble.
 *
 * The run's fit mode comes from GET /api/stacks/ensemble/run-mode/{job}:
 *
 * - Standard and global (pooled) runs: kind 'stack' (py_stacks
 *   blend_predictions on out-of-fold member predictions) with the panel's
 *   elastic-net or non-negative penalty.
 * - Nested runs: kind 'nested' (py_stacks NestedEnsemble, weighted by each
 *   member's RMSE rank within every group, ranked on the earlier half of the
 *   group's test rows and scored on the later half). When the run saved no
 *   per-group fits the request falls back to 'stack', and the panel says so.
 *
 * Displays member weights (the blend intercept separately), the ensemble's
 * metrics next to each member's, and per-group accuracy for nested runs.
 */

import { useState, useCallback, useEffect, useMemo } from 'react';
import { SafePlot as Plot } from '../../components/charts/SafePlot';
import {
  Layers,
  Play,
  Loader2,
  AlertCircle,
  Info,
} from 'lucide-react';
import { Card, CardContent, CardHeader } from '../../components/ui/Card';
import { NoRunEmptyState } from '../../components/common/NoRunEmptyState';
import { Button } from '../../components/ui/Button';
import { Badge } from '../../components/ui/Badge';
import { useChartTheme } from '../../hooks/useChartTheme';
import { countActiveWeights, isActiveWeight, weightBar, weightScale } from './memberWeightBars';
import { MODEBAR_MARGIN_TOP, cardPlotConfig } from '../../components/charts/plotTheme';
import { useResultsStore } from '../../store/resultsStore';
import { ApiError } from '../../api/client';
import {
  buildEnsemble,
  getEnsembleRunMode,
  type EnsembleRequest,
  type EnsembleResponse,
  type EnsembleRunMode,
  type Row,
} from '../../api/diagnostics';
import { EnsembleBuilder } from './EnsembleBuilder';
import type { StacksConfig } from '../../types/modelResults';

const INTERCEPT = '(Intercept)';

/** Columns of an ensemble weight / accuracy row that are not the group label. */
const NON_GROUP_COLUMNS = new Set([
  'model',
  'weight',
  'rank',
  'contribution_pct',
  'rmse',
  'mae',
  'mape',
  'smape',
  'r_squared',
  'n',
]);

interface MemberWeight {
  /** Unique key and hover title: the member name, with its group on nested runs. */
  title: string;
  model: string;
  group: string | null;
  weight: number;
}

/** Name of the group column in nested ensemble rows (the run's group column). */
function groupColumnOf(rows: Row[]): string | null {
  for (const row of rows) {
    const key = Object.keys(row).find((k) => !NON_GROUP_COLUMNS.has(k));
    if (key) return key;
  }
  return null;
}

// Metric tables: smaller text and padding on a phone, and model names that
// wrap anywhere, so four numeric columns fit a 390px screen without scrolling.
const METRIC_TABLE = 'w-full text-xs sm:text-sm';
const HEAD_CELL = 'py-2 px-1.5 sm:px-3 text-[var(--text-muted)] font-medium';
const NAME_CELL = 'py-2 px-1.5 sm:px-3 [overflow-wrap:anywhere]';
const NUMBER_CELL = 'py-2 px-1.5 sm:px-3 text-right font-mono whitespace-nowrap';

function formatNumber(v: unknown, digits = 4): string {
  return typeof v === 'number' && Number.isFinite(v) ? v.toFixed(digits) : '—';
}

/** The run mode when the backend cannot say: blend the fits saved under each name. */
const UNKNOWN_RUN_MODE: EnsembleRunMode = { fit_mode: null, per_group_fits: false };

function headerText(mode: EnsembleRunMode | null): string {
  if (mode?.fit_mode === 'nested') {
    return 'Blend the fitted models within each group, weighted by their RMSE rank on held-out rows';
  }
  if (mode?.fit_mode === 'global') {
    return 'Blend the pooled (global) fits with a penalised linear meta-learner; every group shares one blend';
  }
  return 'Blend the fitted models with a penalised linear meta-learner';
}

export function StackingPanel() {
  const { baseLayout, colors: chartColors } = useChartTheme();
  const { getActiveResult } = useResultsStore();
  const activeResult = getActiveResult();

  // Configuration state
  const [config, setConfig] = useState<StacksConfig>({
    method: 'elastic_net',
    penalty: 0.01,
    mixture: 0.5,
  });

  // Execution state
  const [isCreating, setIsCreating] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);
  const [result, setResult] = useState<EnsembleResponse | null>(null);
  // How the run was fitted (nested / global / standard); null until known.
  const [runMode, setRunMode] = useState<EnsembleRunMode | null>(null);

  const jobId = activeResult?.jobId;
  // Persisted fitted-workflow keys of this run (one per workflow id).
  const ensembleModelIds = useMemo(
    () => Array.from(new Set(activeResult?.filterOptions?.workflows ?? [])),
    [activeResult],
  );
  const groupCount = activeResult?.filterOptions?.groups?.length ?? 0;
  const canStack = ensembleModelIds.length >= 2;

  useEffect(() => {
    setRunMode(null);
    if (!jobId) return undefined;
    let cancelled = false;
    getEnsembleRunMode(jobId)
      .then((mode) => {
        if (!cancelled) setRunMode(mode);
      })
      .catch(() => {
        if (!cancelled) setRunMode(UNKNOWN_RUN_MODE);
      });
    return () => {
      cancelled = true;
    };
  }, [jobId]);

  const isNestedRun = runMode?.fit_mode === 'nested';

  const handleCreateStack = useCallback(async () => {
    if (!jobId || !canStack) return;

    setIsCreating(true);
    setError(null);
    setNotice(null);
    setResult(null);

    const stackRequest: EnsembleRequest = {
      workflow_id: jobId,
      model_ids: ensembleModelIds,
      kind: 'stack',
      meta_learner: 'elastic_net',
      penalty: config.penalty,
      mixture: config.method === 'elastic_net' ? config.mixture : 1,
      non_negative: config.method === 'non_negative',
    };

    try {
      // Decide from the run's recorded fit mode, never from how many groups
      // the outputs carry: a global (pooled) run has groups too.
      const mode = runMode ?? (await getEnsembleRunMode(jobId).catch(() => UNKNOWN_RUN_MODE));
      if (mode.fit_mode === 'nested') {
        // A nested run has no pooled fit to blend: the fit saved under each
        // workflow's own name is one group's, so there is no fallback.
        try {
          setResult(
            await buildEnsemble({
              workflow_id: jobId,
              model_ids: ensembleModelIds,
              kind: 'nested',
              nested_type: 'weighted',
              metric: 'rmse',
            }),
          );
        } catch (e) {
          if (!(e instanceof ApiError) || e.status !== 422) throw e;
          throw new Error(
            `Per-group stacking is not available for this nested run: ${e.message.replace(/\.$/, '')}. ` +
              'Its models were fitted once per group, so they cannot be blended as one model; ' +
              'run the workflow again to save its per-group fits.',
          );
        }
      } else {
        setResult(await buildEnsemble(stackRequest));
        if (mode.fit_mode === null && groupCount >= 2) {
          setNotice(
            'This run does not record whether its models were fitted per group or pooled ' +
              "across groups. The blend uses the fit saved under each workflow's own name.",
          );
        }
      }
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Failed to create stack');
    } finally {
      setIsCreating(false);
    }
  }, [jobId, canStack, ensembleModelIds, runMode, groupCount, config]);

  const weightRows = useMemo(() => result?.weights ?? [], [result]);
  const groupColumn = useMemo(
    () => (result?.kind === 'nested' ? groupColumnOf(weightRows) : null),
    [result, weightRows],
  );
  const memberWeights = useMemo<MemberWeight[]>(
    () =>
      weightRows
        .filter((row) => row.model !== INTERCEPT)
        .map((row) => {
          const model = String(row.model);
          const group = groupColumn && row[groupColumn] != null ? String(row[groupColumn]) : null;
          return {
            title: group ? `${model} · ${group}` : model,
            model,
            group,
            weight: typeof row.weight === 'number' ? row.weight : 0,
          };
        })
        .sort((a, b) => (a.group ?? '').localeCompare(b.group ?? '') || b.weight - a.weight),
    [weightRows, groupColumn],
  );
  const intercept = useMemo(() => {
    const row = weightRows.find((r) => r.model === INTERCEPT);
    return row && typeof row.weight === 'number' ? row.weight : null;
  }, [weightRows]);
  // Only a zero weight is inactive: a negative weight is a term of the blend.
  const activeCount = countActiveWeights(memberWeights.map((m) => m.weight));
  const barScale = useMemo(() => weightScale(memberWeights.map((m) => m.weight)), [memberWeights]);
  const accuracyGroupColumn = useMemo(
    () => (result?.accuracy ? groupColumnOf(result.accuracy) : null),
    [result],
  );

  // Penalty slider in log scale
  const penaltyToSlider = (p: number) => Math.log10(p);
  const sliderToPenalty = (s: number) => Math.pow(10, s);

  if (!activeResult) {
    return (
      <NoRunEmptyState
        shows="This panel combines the run's models into a stacked ensemble."
        icon={Layers}
      />
    );
  }

  const metricRows: Array<{ name: string; rmse: number | null; mae: number | null; r_squared: number | null; isEnsemble: boolean }> = [
    ...(result?.member_metrics ?? []).map((m) => ({
      name: m.model,
      rmse: m.rmse,
      mae: m.mae,
      r_squared: m.r_squared,
      isEnsemble: false,
    })),
    ...(result?.ensemble_metrics
      ? [{
          name: 'Stacked ensemble',
          rmse: result.ensemble_metrics.rmse,
          mae: result.ensemble_metrics.mae,
          r_squared: result.ensemble_metrics.r_squared,
          isEnsemble: true,
        }]
      : []),
  ];

  return (
    <div className="space-y-6">
      {/* Header */}
      <div className="flex items-center justify-between">
        <div className="flex items-center gap-3">
          <Layers className="w-6 h-6 text-[var(--accent-text)]" />
          <div>
            <h2 className="text-lg font-semibold text-[var(--text-primary)]">
              Model Stacking
            </h2>
            <p className="text-sm text-[var(--text-muted)]" data-testid="stacking-mode-text">
              {headerText(runMode)}
            </p>
          </div>
        </div>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-4 gap-6">
        {/* Configuration Panel */}
        <Card>
          <CardHeader>
            <span className="font-medium text-[var(--text-primary)]">Configuration</span>
          </CardHeader>
          <CardContent className="space-y-4">
            {/* Method selector */}
            <div>
              <label className="text-xs text-[var(--text-muted)] block mb-2">Method</label>
              <div className="space-y-2">
                <label className="flex items-center gap-2 cursor-pointer">
                  <input
                    type="radio"
                    name="stack-method"
                    checked={config.method === 'elastic_net'}
                    onChange={() => setConfig((prev) => ({ ...prev, method: 'elastic_net' }))}
                    className="text-[var(--accent-text)] focus:ring-[var(--accent-text)]"
                  />
                  <span className="text-sm text-[var(--text-primary)]">Elastic Net</span>
                </label>
                <label className="flex items-center gap-2 cursor-pointer">
                  <input
                    type="radio"
                    name="stack-method"
                    checked={config.method === 'non_negative'}
                    onChange={() => setConfig((prev) => ({ ...prev, method: 'non_negative' }))}
                    className="text-[var(--accent-text)] focus:ring-[var(--accent-text)]"
                  />
                  <span className="text-sm text-[var(--text-primary)]">Non-Negative</span>
                </label>
              </div>
              {isNestedRun && (
                <p className="mt-2 text-xs text-[var(--text-muted)]">
                  Method, penalty and mixture do not apply to a nested run: each group&apos;s
                  members are weighted by their rank within the group.
                </p>
              )}
            </div>

            {/* Penalty slider (log scale) */}
            <div>
              <label className="text-xs text-[var(--text-muted)] block mb-1">
                Penalty: <span className="font-mono text-[var(--text-primary)]">{config.penalty.toFixed(4)}</span>
              </label>
              <input
                type="range"
                min={-4}
                max={0}
                step={0.1}
                value={penaltyToSlider(config.penalty)}
                onChange={(e) =>
                  setConfig((prev) => ({
                    ...prev,
                    penalty: sliderToPenalty(parseFloat(e.target.value)),
                  }))
                }
                className="w-full accent-[var(--primary)]"
              />
              <div className="flex justify-between text-xs text-[var(--text-muted)]">
                <span>0.0001</span>
                <span>1.0</span>
              </div>
            </div>

            {/* Mixture slider (elastic net only) */}
            {config.method === 'elastic_net' && (
              <div>
                <label className="text-xs text-[var(--text-muted)] block mb-1">
                  Mixture (L1/L2): <span className="font-mono text-[var(--text-primary)]">{config.mixture.toFixed(2)}</span>
                </label>
                <input
                  type="range"
                  min={0}
                  max={1}
                  step={0.05}
                  value={config.mixture}
                  onChange={(e) =>
                    setConfig((prev) => ({
                      ...prev,
                      mixture: parseFloat(e.target.value),
                    }))
                  }
                  className="w-full accent-[var(--primary)]"
                />
                <div className="flex justify-between text-xs text-[var(--text-muted)]">
                  <span>Ridge (0)</span>
                  <span>Lasso (1)</span>
                </div>
              </div>
            )}

            <Button
              variant="primary"
              className="w-full"
              onClick={handleCreateStack}
              disabled={isCreating || !jobId || !canStack}
            >
              {isCreating ? (
                <>
                  <Loader2 className="w-4 h-4 mr-2 animate-spin" />
                  Creating...
                </>
              ) : (
                <>
                  <Play className="w-4 h-4 mr-2" />
                  Create Stack
                </>
              )}
            </Button>
            {!canStack && (
              <p className="text-xs text-[var(--text-muted)]">
                Stacking needs at least two fitted workflows; this run has{' '}
                {ensembleModelIds.length === 1 ? 'one' : 'none'}.
              </p>
            )}
          </CardContent>
        </Card>

        {/* Results Panel */}
        <div className="lg:col-span-3 space-y-4">
          {error && (
            <div
              role="alert"
              className="flex items-center gap-2 px-4 py-3 rounded-lg bg-[color-mix(in_srgb,var(--destructive)_10%,transparent)] border border-[color-mix(in_srgb,var(--destructive)_30%,transparent)]"
            >
              <AlertCircle className="w-4 h-4 text-[var(--destructive)] shrink-0" />
              <span className="text-sm text-[var(--destructive-text)]">{error}</span>
            </div>
          )}

          {notice && (
            <div className="flex items-start gap-2 px-4 py-3 rounded-lg bg-[color-mix(in_srgb,var(--warning)_10%,transparent)] border border-[color-mix(in_srgb,var(--warning)_30%,transparent)]">
              <Info className="w-4 h-4 mt-0.5 text-[var(--warning)] shrink-0" />
              <span className="text-sm text-[var(--text-primary)]">{notice}</span>
            </div>
          )}

          {isCreating && (
            <Card>
              <CardContent className="py-12">
                <div className="flex flex-col items-center justify-center text-center">
                  <Loader2 className="w-8 h-8 text-[var(--accent-text)] animate-spin mb-4" />
                  <p className="text-sm text-[var(--text-muted)]">
                    Creating stacked ensemble...
                  </p>
                </div>
              </CardContent>
            </Card>
          )}

          {!isCreating && !result && !error && (
            <Card>
              <CardContent className="py-12">
                <div className="flex flex-col items-center justify-center text-center">
                  <Layers className="w-8 h-8 text-[var(--text-muted)] mb-4" />
                  <p className="text-sm text-[var(--text-muted)]">
                    Configure blending parameters and click "Create Stack" to build
                    a model ensemble from your fitted models.
                  </p>
                </div>
              </CardContent>
            </Card>
          )}

          {result && (
            <>
              {/* Member Weights */}
              <Card>
                <CardHeader>
                  <div className="flex items-center gap-2 flex-wrap">
                    <span className="font-medium text-[var(--text-primary)]">
                      Member Weights
                    </span>
                    <Badge variant="outline" size="sm">
                      {activeCount} of {memberWeights.length} active
                    </Badge>
                    {result.kind === 'nested' && (
                      <Badge variant="info" size="sm">per group</Badge>
                    )}
                  </div>
                </CardHeader>
                <CardContent>
                  {memberWeights.length === 0 ? (
                    <p className="text-sm text-[var(--text-muted)]">
                      The meta-learner reported no member weights.
                    </p>
                  ) : (
                    <div className="space-y-3">
                      {barScale.diverging && (
                        <p className="text-xs text-[var(--text-muted)]" data-testid="member-weight-legend">
                          Bars start at the centre line (zero): a positive weight runs to the
                          right, a negative weight to the left.
                        </p>
                      )}
                      {memberWeights.map((member) => {
                        const active = isActiveWeight(member.weight);
                        const bar = weightBar(member.weight, barScale);
                        return (
                        // On a phone the label takes its own full-width line(s)
                        // above the bar, so no name is cut off; from `sm` up
                        // label, bar and value share one row. A nested member
                        // shows its group on a line above the model.
                        <div
                          key={member.title}
                          className="flex flex-col gap-1 sm:flex-row sm:items-center sm:gap-3"
                          data-testid="member-weight-row"
                        >
                          <span
                            className={`text-xs sm:text-sm sm:flex-shrink-0 sm:w-56 [overflow-wrap:anywhere] ${
                              active
                                ? 'text-[var(--text-primary)]'
                                : 'text-[var(--text-muted)]'
                            }`}
                            title={member.title}
                            data-testid="member-weight-label"
                          >
                            {member.group && (
                              <span className="block text-[var(--text-muted)]">{member.group}</span>
                            )}
                            <span className="block">{member.model}</span>
                          </span>
                          <div className="flex items-center gap-2 sm:flex-1 sm:gap-3">
                            <div
                              className="relative flex-1 min-w-12 h-5 bg-[var(--bg-tertiary)] rounded-full overflow-hidden"
                              data-testid="member-weight-track"
                            >
                              <div
                                data-testid="member-weight-bar"
                                data-side={bar.side}
                                className={`absolute inset-y-0 transition-[width] ${
                                  bar.side === 'positive'
                                    ? 'bg-[var(--primary)]'
                                    : bar.side === 'negative'
                                      ? 'bg-[var(--destructive)]'
                                      : 'bg-transparent'
                                } ${barScale.diverging ? '' : 'rounded-full'}`}
                                style={{ left: `${bar.leftPct}%`, width: `${bar.widthPct}%` }}
                              />
                              {barScale.diverging && (
                                <div
                                  aria-hidden="true"
                                  className="absolute inset-y-0 w-px bg-[var(--text-muted)]"
                                  style={{ left: `${bar.zeroPct}%` }}
                                />
                              )}
                            </div>
                            <span
                              className={`text-xs sm:text-sm font-mono flex-shrink-0 w-10 sm:w-14 text-right ${
                                active
                                  ? 'text-[var(--text-primary)]'
                                  : 'text-[var(--text-muted)]'
                              }`}
                            >
                              {member.weight.toFixed(2)}
                            </span>
                          </div>
                        </div>
                        );
                      })}
                    </div>
                  )}
                  {intercept !== null && (
                    <p className="mt-3 text-xs text-[var(--text-muted)]">
                      Intercept: <span className="font-mono text-[var(--text-primary)]">{intercept.toFixed(4)}</span>
                    </p>
                  )}
                  {result.out_of_fold?.scheme === 'expanding_window' && (
                    <p className="mt-2 text-xs text-[var(--text-muted)]" data-testid="stack-oof-note">
                      This run has a time-series model, so the weights were learned in time order:
                      each model was refitted on the training rows before each of{' '}
                      {result.out_of_fold.v} consecutive blocks and predicted that block (
                      {result.out_of_fold.n_rows} of {result.out_of_fold.n_train} training rows). No
                      refit saw rows later than the ones it predicted.
                    </p>
                  )}
                  {result.warnings.map((w) => (
                    <p key={w} className="mt-2 text-xs text-[var(--warning-text)]">
                      {w}
                    </p>
                  ))}
                </CardContent>
              </Card>

              {/* Weight Bar Chart */}
              {memberWeights.length > 0 && (
                <Card>
                  {/* The title sits in the card header, not in the figure,
                      where the modebar would cover it on a phone. */}
                  <CardHeader>
                    <span className="font-medium text-[var(--text-primary)]">
                      Ensemble Member Weights
                    </span>
                  </CardHeader>
                  <CardContent className="p-0">
                    {/* Nested members are labelled model over group (two short
                        lines rather than one long one), and automargin keeps
                        the angled labels inside the plot. The modebar keeps to
                        one row at phone width, inside the top margin, so it
                        stays clear of the top tick label. */}
                    <Plot
                      data={[
                        {
                          x: memberWeights.map((w) => w.title),
                          y: memberWeights.map((w) => w.weight),
                          type: 'bar',
                          marker: {
                            color: memberWeights.map((w) =>
                              w.weight < 0 ? chartColors.negative : chartColors.accent,
                            ),
                          },
                          hovertemplate: '%{x}<br>Weight: %{y:.4f}<extra></extra>',
                        },
                      ]}
                      layout={{
                        ...baseLayout,
                        xaxis: {
                          ...baseLayout.xaxis,
                          tickangle: -45,
                          automargin: true,
                          tickmode: 'array',
                          tickvals: memberWeights.map((w) => w.title),
                          ticktext: memberWeights.map((w) =>
                            w.group ? `${w.model}<br>${w.group}` : w.model,
                          ),
                        },
                        yaxis: { ...baseLayout.yaxis, title: { text: 'Weight' }, automargin: true },
                        margin: { t: MODEBAR_MARGIN_TOP, b: 40, l: 60, r: 40 },
                      }}
                      config={cardPlotConfig()}
                      style={{ width: '100%', height: memberWeights.some((w) => w.group) ? '420px' : '350px' }}
                    />
                  </CardContent>
                </Card>
              )}

              {/* Ensemble vs member metrics */}
              {metricRows.length > 0 && (
                <Card>
                  <CardHeader>
                    <span className="font-medium text-[var(--text-primary)]">
                      Ensemble vs Members ({result.eval_split} rows)
                    </span>
                  </CardHeader>
                  <CardContent>
                    <div className="overflow-x-auto">
                      <table className={METRIC_TABLE} aria-label="Ensemble and member metrics">
                        <thead>
                          <tr className="border-b border-[var(--border-primary)]">
                            <th className={`text-left ${HEAD_CELL}`}>Model</th>
                            <th className={`text-right ${HEAD_CELL}`}>RMSE</th>
                            <th className={`text-right ${HEAD_CELL}`}>MAE</th>
                            <th className={`text-right ${HEAD_CELL}`}>R²</th>
                          </tr>
                        </thead>
                        <tbody>
                          {metricRows.map((row) => (
                            <tr
                              key={row.name}
                              className={`border-b border-[var(--border-primary)] last:border-0 ${
                                row.isEnsemble ? 'font-semibold' : ''
                              }`}
                            >
                              <td className={`${NAME_CELL} text-[var(--text-primary)]`}>{row.name}</td>
                              <td className={NUMBER_CELL}>{formatNumber(row.rmse)}</td>
                              <td className={NUMBER_CELL}>{formatNumber(row.mae)}</td>
                              <td className={NUMBER_CELL}>{formatNumber(row.r_squared)}</td>
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </div>
                  </CardContent>
                </Card>
              )}

              {/* Nested runs: per-group accuracy of each member and the ensemble */}
              {result.accuracy && result.accuracy.length > 0 && (
                <Card>
                  <CardHeader>
                    <span className="font-medium text-[var(--text-primary)]">
                      {result.selection?.ranked_on === 'earlier_half'
                        ? `Per-Group Accuracy (later ${result.eval_split} rows)`
                        : `Per-Group Accuracy (${result.eval_split} rows)`}
                    </span>
                  </CardHeader>
                  <CardContent>
                    {result.selection && (
                      <p className="mb-3 text-xs text-[var(--text-muted)]" data-testid="nested-selection-note">
                        {result.selection.ranked_on === 'earlier_half'
                          ? `Weights were chosen on the earlier half of each group's ${result.eval_split} rows ` +
                            `(${result.selection.n_ranking_rows} rows). These scores use the later half ` +
                            `(${result.selection.n_scored_rows} rows), which played no part in choosing them.`
                          : 'Weights are equal within each group, so no rows were used to choose them; ' +
                            `the scores use all ${result.selection.n_scored_rows} ${result.eval_split} rows.`}
                      </p>
                    )}
                    <div className="overflow-x-auto">
                      <table className={METRIC_TABLE} aria-label="Per-group ensemble accuracy">
                        <thead>
                          <tr className="border-b border-[var(--border-primary)]">
                            {/* Below `sm` the group moves into the model cell. */}
                            <th className={`hidden sm:table-cell text-left ${HEAD_CELL}`}>Group</th>
                            <th className={`text-left ${HEAD_CELL}`}>Model</th>
                            <th className={`text-right ${HEAD_CELL}`}>RMSE</th>
                            <th className={`text-right ${HEAD_CELL}`}>MAE</th>
                            <th className={`text-right ${HEAD_CELL}`}>R²</th>
                          </tr>
                        </thead>
                        <tbody>
                          {result.accuracy.map((row, i) => {
                            const isEnsemble = row.model === 'ensemble';
                            const group = accuracyGroupColumn ? String(row[accuracyGroupColumn] ?? '—') : '—';
                            return (
                              <tr
                                key={i}
                                className={`border-b border-[var(--border-primary)] last:border-0 ${
                                  isEnsemble ? 'font-semibold' : ''
                                }`}
                              >
                                <td className={`hidden sm:table-cell ${NAME_CELL} text-[var(--text-primary)]`}>
                                  {group}
                                </td>
                                <td className={`${NAME_CELL} text-[var(--text-primary)]`}>
                                  <span className="block sm:hidden text-[var(--text-muted)] font-normal">
                                    {group}
                                  </span>
                                  {isEnsemble ? 'Stacked ensemble' : String(row.model)}
                                </td>
                                <td className={NUMBER_CELL}>{formatNumber(row.rmse)}</td>
                                <td className={NUMBER_CELL}>{formatNumber(row.mae)}</td>
                                <td className={NUMBER_CELL}>{formatNumber(row.r_squared)}</td>
                              </tr>
                            );
                          })}
                        </tbody>
                      </table>
                    </div>
                  </CardContent>
                </Card>
              )}
            </>
          )}
        </div>
      </div>
      {jobId && ensembleModelIds.length >= 2 && (
        <EnsembleBuilder jobId={jobId} modelIds={ensembleModelIds} />
      )}
    </div>
  );
}
