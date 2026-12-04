/**
 * SHAP view of the Explain tab: summary (importance, one observation's
 * waterfall, dependence), temporal and interactions, for one model and group.
 *
 * The view keeps its state while another Explain view is shown (`active`
 * false renders nothing and fetches nothing), so returning to it restores the
 * observation, feature and sub-view that were selected.
 */

import { useCallback, useEffect, useMemo, useState } from 'react';
import { Activity, AlertCircle, BarChart3, GitBranch, Loader2, Sparkles } from 'lucide-react';

import {
  computeShap,
  getShapInteractions,
  getShapObservations,
  getShapStatus,
} from '../../api/interpret';
import { SafePlot as Plot } from '../../components/charts/SafePlot';
import {
  getPlotThemeColors,
  MODEBAR_TITLE_MARGIN_TOP,
  plotConfig,
  titleBelowModebar,
  wrapAxisLabel,
} from '../../components/charts/plotTheme';
import { ShapLoadingSkeleton } from '../../components/common/LoadingSkeleton';
import {
  ShapSummaryPlot,
  ShapWaterfallPlot,
  ShapDependencePlot,
  ShapTemporalPlot,
  ShapPooledBadge,
  pooledShapNote,
} from '../../components/interpret';
import { Button } from '../../components/ui/Button';
import { Select } from '../../components/ui/Select';
import { toast } from '../../components/ui/toastStore';
import { useContainerWidth } from '../../hooks/useContainerWidth';
import { useModelSelectionStore } from '../../store/modelSelectionStore';
import { useNavigationStore } from '../../store/navigationStore';
import { serverBacked } from '../../store/resultsStore';
import { useThemeStore } from '../../store/themeStore';
import type { InteractionData, ShapObservations } from '../../types';
import type { CoefficientRow, WorkflowResult } from '../../types/modelResults';
import { ImportedFeatureNotice } from '../dashboard/ImportedFeatureNotice';
import { outputDay } from '../../utils/outputDates';
import {
  normalizeShapStatus,
  shapComputeErrorText,
  shapEmptyCopy,
  type ShapStatus,
} from './shapStatus';

type ShapSubView = 'summary' | 'temporal' | 'interactions';

const CHART_FONT_SIZE = 12;

export interface ShapViewProps {
  /** False while another Explain view is shown: nothing renders or loads. */
  active: boolean;
  activeResult: WorkflowResult | null;
  /** `model_id` of the selected model. */
  modelId: string;
  /** Group of the selected entry, if it is a group's entry of a grouped run. */
  group: string | undefined;
  /** Coefficient rows of the selected model/group (they name its features). */
  coefficients: CoefficientRow[];
}

export function ShapView({
  active,
  activeResult,
  modelId: selectedModelId,
  group: selectedGroup,
  coefficients,
}: ShapViewProps) {
  const isDark = useThemeStore((s) => s.theme) === 'dark';
  const colors = getPlotThemeColors(isDark);
  const chartConfig = plotConfig();

  // `observation_id` of the explained test row shown in the waterfall.
  const [shapObservationIndex, setShapObservationIndex] = useState(0);
  // The explained test rows of the selected model/group (ids + dates).
  const [shapObservations, setShapObservations] = useState<ShapObservations | null>(null);
  const [shapFeature, setShapFeature] = useState('');

  const [shapSubView, setShapSubView] = useState<ShapSubView>('summary');
  const [interactionData, setInteractionData] = useState<InteractionData | null>(null);
  const [interactionLoading, setInteractionLoading] = useState(false);
  const [interactionError, setInteractionError] = useState<string | null>(null);
  // Width of the interactions view: the heatmap lays out for phone width.
  const { ref: interactionsRef, width: interactionsWidth } = useContainerWidth<HTMLDivElement>();

  // The SHAP observation selector lists the rows SHAP actually explained (a
  // random test sample, or a group's rows of it), by their own ids and dates,
  // so every option resolves to a waterfall.
  const shapObservationOptions = useMemo(
    () =>
      (shapObservations?.observations ?? []).map((o) => {
        let dateLabel = '';
        if (o.date) dateLabel = outputDay(o.date) ?? '';
        return {
          value: String(o.observation_id),
          label: dateLabel || `Obs ${o.observation_id}`,
        };
      }),
    [shapObservations],
  );

  // Human-readable label (date or "Obs N") for the currently selected SHAP
  // observation — used in the waterfall title.
  const shapObservationLabel = useMemo(() => {
    const opt = shapObservationOptions.find((o) => o.value === String(shapObservationIndex));
    return opt ? opt.label : `Obs ${shapObservationIndex}`;
  }, [shapObservationOptions, shapObservationIndex]);

  // Load the explained rows for the observation selector, and keep the
  // selected observation one of them. Imported results have no backend job.
  const shapObservationsJobId = serverBacked(activeResult)
    ? activeResult?.jobId || activeResult?.id || ''
    : '';

  // Whether this model has SHAP values at all. Asked first, so a model
  // without them gets one message for the whole view, not one error per plot.
  // null while the answer is on its way.
  const [shapStatus, setShapStatus] = useState<ShapStatus | null>(null);
  const [shapComputing, setShapComputing] = useState(false);
  const [shapComputeError, setShapComputeError] = useState<string | null>(null);
  const loadShapStatus = useCallback(
    () =>
      getShapStatus({
        workflow_id: shapObservationsJobId,
        model_id: selectedModelId,
        group: selectedGroup,
      })
        .then(normalizeShapStatus)
        // A server that cannot say: load the plots, each reports for itself.
        .catch(() => normalizeShapStatus(null)),
    [shapObservationsJobId, selectedModelId, selectedGroup],
  );
  useEffect(() => {
    if (!active || !shapObservationsJobId || !selectedModelId) return;
    let cancelled = false;
    /* eslint-disable react-hooks/set-state-in-effect */
    setShapStatus(null);
    setShapComputeError(null);
    /* eslint-enable react-hooks/set-state-in-effect */
    loadShapStatus().then((status) => {
      if (!cancelled) setShapStatus(status);
    });
    return () => { cancelled = true; };
  }, [active, shapObservationsJobId, selectedModelId, loadShapStatus]);
  const shapReady = shapStatus?.state === 'ready';

  const computeShapNow = async () => {
    setShapComputing(true);
    setShapComputeError(null);
    try {
      await computeShap({
        workflow_id: shapObservationsJobId,
        model_id: selectedModelId,
        group: selectedGroup,
      });
    } catch (err) {
      setShapComputeError(shapComputeErrorText(err));
    }
    // Either way, show what the run holds now.
    setShapStatus(await loadShapStatus());
    setShapComputing(false);
  };

  useEffect(() => {
    if (!active || !shapReady || shapSubView !== 'summary') return;
    if (!shapObservationsJobId || !selectedModelId) return;

    let cancelled = false;
    // eslint-disable-next-line react-hooks/set-state-in-effect
    setShapObservations(null);
    getShapObservations({
      workflow_id: shapObservationsJobId,
      model_id: selectedModelId,
      group: selectedGroup,
    })
      .then((data) => {
        if (cancelled) return;
        setShapObservations(data);
        const ids = data.observations.map((o) => o.observation_id);
        setShapObservationIndex((current) =>
          ids.length === 0 || ids.includes(current) ? current : ids[0],
        );
      })
      .catch(() => {
        // The summary card shows why SHAP is unavailable; the selector stays empty.
        if (!cancelled) setShapObservations(null);
      });
    return () => { cancelled = true; };
  }, [active, shapReady, shapSubView, shapObservationsJobId, selectedModelId, selectedGroup]);

  // Fetch SHAP interaction data when the interactions sub-view is selected.
  useEffect(() => {
    if (!active || !shapReady || shapSubView !== 'interactions') return;
    // BR1: skip server round-trip for imported results (no backend job → 404).
    if (!serverBacked(activeResult)) return;
    const shapJobId = activeResult?.jobId || activeResult?.id;
    if (!shapJobId || !selectedModelId) return;

    let cancelled = false;
    /* eslint-disable react-hooks/set-state-in-effect */
    setInteractionLoading(true);
    setInteractionError(null);
    /* eslint-enable react-hooks/set-state-in-effect */

    getShapInteractions({
      workflow_id: shapJobId,
      model_id: selectedModelId,
      group: selectedGroup,
    })
      .then(data => {
        if (!cancelled) setInteractionData(data);
      })
      .catch(err => {
        if (!cancelled) {
          const msg = err instanceof Error ? err.message : 'Failed to load interaction data';
          setInteractionError(msg);
          toast.error('SHAP Interactions', msg);
        }
      })
      .finally(() => {
        if (!cancelled) setInteractionLoading(false);
      });

    return () => { cancelled = true; };
  }, [active, shapReady, shapSubView, activeResult?.jobId, activeResult?.id, selectedModelId, selectedGroup]);

  if (!active) return null;

  // BR1: SHAP is computed server-side from the live fitted model. Imported
  // results have no backend job, so every SHAP endpoint would 404. Show an
  // explicit notice instead of issuing requests that fail.
  if (!serverBacked(activeResult)) {
    return <ImportedFeatureNotice feature="SHAP analysis" />;
  }
  // MD-7: Build the correct job_id for SHAP lookups (must be the UUID jobId, not display name)
  const shapWorkflowId = activeResult?.jobId || activeResult?.id || '';

  if (shapStatus === null) {
    return <ShapLoadingSkeleton />;
  }
  // No SHAP values for this model: one message for the whole view. The
  // sub-view tabs and the Observation and Feature controls have nothing to
  // act on, so they are not shown.
  const emptyCopy = shapEmptyCopy(shapStatus);
  if (emptyCopy) {
    return (
      <div
        className="flex flex-col items-center justify-center gap-3 py-12 text-center"
        data-testid="shap-empty-state"
      >
        <BarChart3 className="h-10 w-10 text-[var(--text-muted)] opacity-50" aria-hidden="true" />
        <p className="text-sm font-medium text-[var(--text-primary)]">{emptyCopy.title}</p>
        <p className="max-w-md text-xs text-[var(--text-muted)]">{emptyCopy.body}</p>
        {shapComputing ? (
          <p
            className="flex items-center gap-2 text-xs text-[var(--text-muted)]"
            role="status"
            data-testid="shap-computing"
          >
            <Loader2 className="h-4 w-4 animate-spin" aria-hidden="true" />
            Computing SHAP values. This can take a minute or two.
          </p>
        ) : (
          emptyCopy.canCompute && (
            <Button variant="primary" size="sm" onClick={computeShapNow}>
              <Sparkles className="mr-1.5 h-4 w-4" aria-hidden="true" />
              Compute SHAP for this model
            </Button>
          )
        )}
        {shapComputeError && !shapComputing && (
          <p
            role="alert"
            data-testid="shap-compute-error"
            className="max-w-md rounded-lg border border-[color-mix(in_srgb,var(--destructive)_30%,transparent)] bg-[color-mix(in_srgb,var(--destructive)_10%,transparent)] px-3 py-2 text-xs text-[var(--destructive-text)]"
          >
            {shapComputeError}
          </p>
        )}
        {emptyCopy.showAlternatives && (
          <div className="flex flex-wrap justify-center gap-2">
            <Button
              variant="outline"
              size="sm"
              onClick={() => useModelSelectionStore.getState().setView('explain', 'relationships')}
            >
              <GitBranch className="mr-1.5 h-4 w-4" aria-hidden="true" />
              Open Relationships
            </Button>
            <Button
              variant="outline"
              size="sm"
              onClick={() => {
                useModelSelectionStore.getState().setView('details', 'model_diagnostics');
                useNavigationStore.getState().navigateToDashboard('details');
              }}
            >
              <BarChart3 className="mr-1.5 h-4 w-4" aria-hidden="true" />
              Open the Importance view
            </Button>
          </div>
        )}
        {emptyCopy.adminDetail && (
          <details className="max-w-md text-xs text-[var(--text-muted)]">
            <summary className="cursor-pointer">Administrator details</summary>
            <p className="mt-1" data-testid="shap-admin-detail">
              {emptyCopy.adminDetail}
            </p>
          </details>
        )}
      </div>
    );
  }

  // Build feature options from coefficients or a fallback
  const featureOptions = coefficients
    .filter(c => c.variable !== 'Intercept')
    .map(c => ({ value: c.variable, label: c.variable }));

  // Auto-select first feature if none selected
  const activeFeature = shapFeature || (featureOptions.length > 0 ? featureOptions[0].value : '');

  return (
    <div className="space-y-4">
      {/* SHAP sub-view selector (Task 2 & 3) */}
      <div className="flex gap-1 p-0.5 rounded-lg bg-[var(--bg-tertiary)]">
        {([
          { key: 'summary', label: 'Summary' },
          { key: 'temporal', label: 'Temporal' },
          { key: 'interactions', label: 'Interactions' },
        ] as const).map(tab => (
          <button
            key={tab.key}
            onClick={() => setShapSubView(tab.key)}
            className={`flex-1 px-3 py-1.5 rounded-md text-xs font-medium transition-colors ${
              shapSubView === tab.key
                ? 'bg-[var(--primary)] text-[var(--on-primary)]'
                : 'text-[var(--text-muted)] hover:text-[var(--text-primary)]'
            }`}
          >
            {tab.label}
          </button>
        ))}
      </div>

      {/* Summary sub-view (original SHAP content) */}
      {shapSubView === 'summary' && (
        <>
          <ShapSummaryPlot
            workflowId={shapWorkflowId}
            modelId={selectedModelId}
            group={selectedGroup}
          />

          {/* Task 3a + 3c: top row keeps ONLY the observation selector.
              Select observations by DATE (falls back to "Obs N" when a row
              has no date). The dependence-feature selector moved down to
              the dependence plot section where it logically belongs. */}
          <div className="ipad-portrait-stack grid grid-cols-1 md:grid-cols-2 gap-4 items-end">
            <div className="ipad-portrait-full">
              <label className="text-xs text-[var(--text-muted)] mb-1 block">Observation (by date)</label>
              {shapObservationOptions.length > 0 ? (
                <Select
                  options={shapObservationOptions}
                  value={String(shapObservationIndex)}
                  onChange={(value) => setShapObservationIndex(Math.max(0, parseInt(value, 10) || 0))}
                />
              ) : (
                // A number box here could only name rows SHAP never explained.
                <p className="text-xs text-[var(--text-muted)]">
                  {shapObservations
                    ? 'No explained rows for this selection.'
                    : 'Loading the explained rows…'}
                </p>
              )}
            </div>
          </div>

          {/* Drawn once the selected observation is one SHAP explained. */}
          {shapObservationOptions.some((o) => o.value === String(shapObservationIndex)) && (
            <ShapWaterfallPlot
              workflowId={shapWorkflowId}
              observationIndex={shapObservationIndex}
              observationLabel={shapObservationLabel}
              modelId={selectedModelId}
              group={selectedGroup}
            />
          )}

          {/* Task 3c: dependence-feature selector now sits directly above
              the SHAP Dependence Plot, not in the top control row. */}
          {featureOptions.length > 0 && (
            <div className="max-w-xs">
              <label className="text-xs text-[var(--text-muted)] mb-1 block">Feature for Dependence Plot</label>
              <Select
                options={featureOptions}
                value={activeFeature}
                onChange={(value) => setShapFeature(value)}
              />
            </div>
          )}

          {activeFeature && (
            <ShapDependencePlot
              workflowId={shapWorkflowId}
              feature={activeFeature}
              modelId={selectedModelId}
              group={selectedGroup}
            />
          )}
        </>
      )}

      {/* Temporal sub-view (Task 2) */}
      {shapSubView === 'temporal' && (
        <ShapTemporalPlot
          workflowId={shapWorkflowId}
          modelId={selectedModelId}
          group={selectedGroup}
        />
      )}

      {/* Interactions sub-view (Task 3) */}
      {shapSubView === 'interactions' && (
        <div ref={interactionsRef}>
          {interactionLoading && (
            <ShapLoadingSkeleton />
          )}
          {interactionError && (
            <div className="flex flex-col items-center justify-center py-12 text-[var(--text-muted)]">
              <AlertCircle className="w-8 h-8 mb-3 text-[var(--warning)]" />
              <p className="text-sm text-[var(--warning-text)] mb-2">Could not load interaction data</p>
              <p className="text-xs text-[var(--text-muted)] max-w-md text-center mb-4">
                {interactionError}
              </p>
              <Button
                variant="outline"
                size="sm"
                onClick={() => {
                  setInteractionError(null);
                  setInteractionLoading(true);
                  const shapJobId = activeResult?.jobId || activeResult?.id;
                  if (shapJobId && selectedModelId) {
                    getShapInteractions({
                      workflow_id: shapJobId,
                      model_id: selectedModelId,
                      group: selectedGroup,
                    })
                      .then(data => setInteractionData(data))
                      .catch(err => {
                        const msg = err instanceof Error ? err.message : 'Failed to load interaction data';
                        setInteractionError(msg);
                      })
                      .finally(() => setInteractionLoading(false));
                  } else {
                    setInteractionLoading(false);
                  }
                }}
              >
                <Activity className="w-4 h-4 mr-1.5" />
                Retry
              </Button>
            </div>
          )}
          {!interactionLoading && !interactionError && interactionData && interactionData.feature_pairs.length > 0 && (() => {
            // Build N x N heatmap from feature_pairs and values
            const allFeatures = [...new Set(interactionData.feature_pairs.flatMap(pair => pair))];
            const n = allFeatures.length;
            const matrix: number[][] = Array.from({ length: n }, () => Array(n).fill(0));

            interactionData.feature_pairs.forEach((pair, idx) => {
              const i = allFeatures.indexOf(pair[0]);
              const j = allFeatures.indexOf(pair[1]);
              // values is a 2D array; use the mean of each pair's values as the interaction magnitude
              const vals = interactionData.values[idx];
              const magnitude = vals && vals.length > 0
                ? vals.reduce((s, v) => s + Math.abs(v), 0) / vals.length
                : 0;
              matrix[i][j] = magnitude;
              matrix[j][i] = magnitude;
            });

            // Long names (dummies, cracking spreads) wrap onto two lines;
            // the margins grow with the longest wrapped line so no label
            // is cut at the plot edge.
            const wrapped = allFeatures.map((name) => wrapAxisLabel(name, 16));
            const longestLine = Math.max(
              8,
              ...wrapped.flatMap((label) => label.split('<br>').map((line) => line.length)),
            );
            const labelMargin = Math.min(220, Math.round(longestLine * CHART_FONT_SIZE * 0.62) + 24);
            // Phone width: the matrix is symmetric, so the columns drop
            // their labels (the rows name them) and the colour bar moves
            // below the plot, leaving the cells room to be read.
            const narrowHeatmap = interactionsWidth > 0 && interactionsWidth < 560;
            return (
              <>
              {interactionData.pooled && (
                <div className="mb-2 flex flex-wrap items-center gap-2 text-xs text-[var(--text-muted)]">
                  <ShapPooledBadge flags={interactionData} group={selectedGroup} />
                  <span>{pooledShapNote(interactionData, selectedGroup)}</span>
                </div>
              )}
              {interactionData.approximate && (
                <div
                  className="mb-2 flex items-center gap-2 rounded-md border border-[color-mix(in_srgb,var(--warning)_40%,transparent)] bg-[color-mix(in_srgb,var(--warning)_10%,transparent)] px-3 py-2 text-xs text-[var(--warning-text)]"
                  role="note"
                >
                  <AlertCircle className="w-4 h-4 shrink-0" />
                  <span>
                    Approximate interactions — derived from SHAP-magnitude
                    correlation{interactionData.method ? ` (${interactionData.method})` : ''},
                    not exact SHAP interaction values.
                  </span>
                </div>
              )}
              {narrowHeatmap && (
                <p className="mb-1 text-xs text-[var(--text-muted)]">
                  Columns list the same features as the rows, in the same order.
                </p>
              )}
              <Plot
                data={[{
                  z: matrix,
                  x: wrapped,
                  y: wrapped,
                  customdata: allFeatures.map((row) => allFeatures.map((col) => [row, col])),
                  type: 'heatmap',
                  colorscale: [
                    // Zero-value colour: the resolved paper (surface) colour.
                    [0, colors.paper],
                    [0.5, '#10b981'],
                    [1, '#065f46'],
                  ],
                  colorbar: narrowHeatmap
                    ? { orientation: 'h', y: -0.08, yanchor: 'top', thickness: 12, len: 1 }
                    : { thickness: 14 },
                  hovertemplate: '%{customdata[0]} x %{customdata[1]}<br>Interaction: %{z:.4f}<extra></extra>',
                } as never]}
                layout={{
                  title: titleBelowModebar('SHAP Feature Interactions', { color: colors.text, size: 14 }),
                  paper_bgcolor: colors.paper,
                  plot_bgcolor: colors.background,
                  font: { color: colors.text, size: CHART_FONT_SIZE },
                  xaxis: narrowHeatmap
                    ? { showticklabels: false }
                    : { tickangle: -45, automargin: true },
                  yaxis: { autorange: 'reversed', automargin: true } as never,
                  margin: {
                    t: MODEBAR_TITLE_MARGIN_TOP,
                    b: narrowHeatmap ? 64 : labelMargin,
                    l: labelMargin,
                    r: narrowHeatmap ? 12 : 30,
                  },
                  height: Math.max(
                    400,
                    n * 38 + (narrowHeatmap ? 64 : labelMargin) + MODEBAR_TITLE_MARGIN_TOP,
                  ),
                }}
                config={chartConfig}
                style={{ width: '100%' }}
              />
              </>
            );
          })()}
          {!interactionLoading && !interactionError && (!interactionData || interactionData.feature_pairs.length === 0) && (
            <div className="flex flex-col items-center justify-center py-12 text-[var(--text-muted)]">
              <AlertCircle className="w-8 h-8 mb-3 opacity-50" />
              <p className="text-sm">No SHAP interaction data available</p>
            </div>
          )}
        </div>
      )}
    </div>
  );
}
