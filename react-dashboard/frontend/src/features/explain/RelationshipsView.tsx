/**
 * Relationships view of the Explain tab: a PDP, ICE or ALE curve of one
 * feature for one model and group, generated on request.
 *
 * The view keeps its state while another Explain view is shown (`active`
 * false renders nothing), so returning to it restores the feature, plot type
 * and curve.
 */

import { useCallback, useEffect, useMemo, useState } from 'react';
import { AlertCircle, GitBranch, Loader2 } from 'lucide-react';

import { RelationshipLoadingSkeleton } from '../../components/common/LoadingSkeleton';
import { Badge } from '../../components/ui/Badge';
import { Button } from '../../components/ui/Button';
import { Select } from '../../components/ui/Select';
import { ALEPlot } from '../../components/visualizations/ALEPlot';
import { ICEPlot, type ICECurve, type PDPLine } from '../../components/visualizations/ICEPlot';
import { SimplePDPPlot } from '../../components/visualizations/PDPPlot';
import { apiClient } from '../../services/apiClient';
import { serverBacked } from '../../store/resultsStore';
import { useThemeStore } from '../../store/themeStore';
import type { CoefficientRow, WorkflowResult } from '../../types/modelResults';
import { ImportedFeatureNotice } from '../dashboard/ImportedFeatureNotice';
import { allGroupsLabel, relationshipScopeNote, type FitKind } from '../dashboard/modelDetailsHelpers';
import {
  relationshipAxisTitles,
  relationshipCaveats,
  relationshipErrorText,
  relationshipFeatureOptions,
  relationshipRugNote,
} from './relationshipHelpers';

type RelationshipPlotType = 'PDP' | 'ICE' | 'ALE';

type RelationshipData = Awaited<ReturnType<typeof apiClient.getPDPData>>;

export interface RelationshipsViewProps {
  /** False while another Explain view is shown: nothing renders. */
  active: boolean;
  activeResult: WorkflowResult | null;
  /** `model_id` of the selected model. */
  modelId: string;
  /** Group of the selected entry, if it is a group's entry of a grouped run. */
  group: string | undefined;
  /** Coefficient rows of the selected model/group (they name its features). */
  coefficients: CoefficientRow[];
  /** How the selected model was fitted (global / pooled / nested / single). */
  fitKind: FitKind | undefined;
  /** Formula of the selected model: names its inputs when it has no coefficient rows. */
  formula?: string | null;
}

export function RelationshipsView({
  active,
  activeResult,
  modelId: selectedModelId,
  group: selectedGroup,
  coefficients,
  fitKind: selectedFitKind,
  formula,
}: RelationshipsViewProps) {
  const isDark = useThemeStore((s) => s.theme) === 'dark';

  const [relationshipFeature, setRelationshipFeature] = useState<string>('');
  const [relationshipPlotType, setRelationshipPlotType] = useState<RelationshipPlotType>('PDP');
  const [relationshipData, setRelationshipData] = useState<RelationshipData | null>(null);
  const [relationshipLoading, setRelationshipLoading] = useState(false);
  const [relationshipError, setRelationshipError] = useState<string | null>(null);

  // Input columns of the selected model: never an intercept, an ARIMA lag or
  // variance term, or another model parameter.
  const relFeatureOptions = useMemo(
    () => relationshipFeatureOptions(coefficients, formula),
    [coefficients, formula],
  );

  const fetchRelationshipData = useCallback(async () => {
    if (!activeResult?.jobId || !selectedModelId || !relationshipFeature) return;

    setRelationshipLoading(true);
    setRelationshipError(null);

    try {
      const data = await apiClient.getPDPData(
        activeResult.jobId,
        selectedModelId,
        relationshipFeature,
        relationshipPlotType === 'ICE',
        relationshipPlotType,
        selectedGroup,
      );
      setRelationshipData(data);
    } catch (err) {
      // One inline message in plain words: no toast over the controls, and
      // never the server's own text.
      setRelationshipError(relationshipErrorText(relationshipFeature, relationshipPlotType, err));
      setRelationshipData(null);
    } finally {
      setRelationshipLoading(false);
    }
  }, [activeResult?.jobId, selectedModelId, selectedGroup, relationshipFeature, relationshipPlotType]);

  // A curve belongs to the model and group it was generated for.
  useEffect(() => {
    setRelationshipData(null);
    setRelationshipError(null);
  }, [activeResult?.jobId, selectedModelId, selectedGroup]);

  // Select the first feature, and again when the selected model does not
  // have the feature chosen for another model.
  useEffect(() => {
    if (!active || relFeatureOptions.length === 0) return;
    if (!relFeatureOptions.some((o) => o.value === relationshipFeature)) {
      setRelationshipFeature(relFeatureOptions[0].value);
    }
  }, [active, relationshipFeature, relFeatureOptions]);

  const axisTitles = relationshipAxisTitles(
    relationshipPlotType,
    relationshipData?.variable ?? relationshipFeature,
    relationshipData?.outcome,
  );
  const rugNote = relationshipRugNote(
    relationshipData?.variable ?? relationshipFeature,
    relationshipData?.observed_values,
  );

  if (!active) return null;

  // BR1: PDP / ICE relationship curves are computed server-side by
  // perturbing the live fitted model. Imported results have no backend
  // job, so the PDP endpoint 404s ("Generate" produced no curve). Gate it.
  if (!serverBacked(activeResult)) {
    return <ImportedFeatureNotice feature="Relationship plots (PDP/ICE)" />;
  }
  if (relFeatureOptions.length === 0) {
    return (
      <div className="flex flex-col items-center justify-center py-12 text-[var(--text-muted)]">
        <AlertCircle className="w-12 h-12 mb-4 opacity-50" />
        <p className="text-sm font-medium">No input columns are recorded for this model</p>
        <p className="text-xs max-w-md mt-1 text-center">
          This run stores neither a coefficient or importance table nor a formula that names the
          model's inputs, so there is no feature to draw a curve for. Choose another entry in
          Selected Model.
        </p>
      </div>
    );
  }

  return (
    <div className="space-y-4">
      {/* Controls */}
      <div className="flex flex-wrap items-end gap-4">
        <div className="flex-1 min-w-[180px]">
          <label className="text-xs text-[var(--text-muted)] mb-1 block">Feature</label>
          <Select
            options={relFeatureOptions}
            value={relationshipFeature}
            onChange={(value) => {
              setRelationshipFeature(value);
              setRelationshipData(null);
              setRelationshipError(null);
            }}
          />
        </div>
        <div className="min-w-[120px]">
          <label className="text-xs text-[var(--text-muted)] mb-1 block">Plot Type</label>
          <Select
            options={[
              { value: 'PDP', label: 'PDP' },
              { value: 'ICE', label: 'ICE' },
              { value: 'ALE', label: 'ALE' },
            ]}
            value={relationshipPlotType}
            onChange={(value) => {
              setRelationshipPlotType(value as RelationshipPlotType);
              setRelationshipData(null);
              setRelationshipError(null);
            }}
          />
        </div>
        <Button
          variant="primary"
          size="sm"
          onClick={fetchRelationshipData}
          disabled={relationshipLoading || !relationshipFeature}
        >
          {relationshipLoading ? (
            <Loader2 className="w-4 h-4 animate-spin mr-1.5" />
          ) : (
            <GitBranch className="w-4 h-4 mr-1.5" />
          )}
          {relationshipLoading ? 'Loading...' : 'Generate'}
        </Button>
      </div>

      {/* Loading skeleton */}
      {relationshipLoading && (
        <RelationshipLoadingSkeleton />
      )}

      {/* Error */}
      {relationshipError && (
        <div
          role="alert"
          data-testid="relationship-error"
          className="flex items-center gap-2 px-3 py-2 rounded-lg bg-[color-mix(in_srgb,var(--destructive)_10%,transparent)] border border-[color-mix(in_srgb,var(--destructive)_30%,transparent)] text-sm text-[var(--destructive-text)]"
        >
          <AlertCircle className="w-4 h-4 flex-shrink-0" />
          <span>{relationshipError}</span>
        </div>
      )}

      {/* Results */}
      {!relationshipLoading && relationshipData && (
        <div>
          {(() => {
            // Which model and rows the curve comes from, for a grouped run.
            const scopeNote = relationshipScopeNote(relationshipData, selectedFitKind);
            if (!scopeNote) return null;
            return (
              <div
                className="mb-2 flex flex-wrap items-center gap-2 text-xs text-[var(--text-muted)]"
                data-testid="relationship-scope"
              >
                {relationshipData.pooled && (
                  <Badge variant="info" size="sm" className="whitespace-nowrap">
                    {allGroupsLabel(selectedFitKind)}
                  </Badge>
                )}
                <span>{scopeNote}</span>
              </div>
            );
          })()}
          {relationshipData.approximation && (
            <div
              className="mb-2 flex items-center gap-2 rounded-md border border-[color-mix(in_srgb,var(--warning)_40%,transparent)] bg-[color-mix(in_srgb,var(--warning)_10%,transparent)] px-3 py-2 text-xs text-[var(--warning-text)]"
              role="note"
            >
              <AlertCircle className="w-4 h-4 shrink-0" />
              <span>
                Approximate {relationshipPlotType} — linear-from-coefficients
                estimate{relationshipData.method ? ` (${relationshipData.method})` : ''}, valid
                only for linear models. Not a true partial-dependence curve.
              </span>
            </div>
          )}
          {relationshipCaveats(relationshipData.caveats).map((caveat) => (
            <div
              key={caveat.message}
              className="mb-2 flex items-start gap-2 rounded-md border border-[color-mix(in_srgb,var(--warning)_40%,transparent)] bg-[color-mix(in_srgb,var(--warning)_10%,transparent)] px-3 py-2 text-xs text-[var(--text-primary)]"
              role="note"
              data-testid={`relationship-caveat-${caveat.code}`}
            >
              <AlertCircle className="mt-0.5 w-4 h-4 shrink-0 text-[var(--warning)]" />
              <span>{caveat.message}</span>
            </div>
          ))}
          {relationshipPlotType === 'PDP' && (
            <SimplePDPPlot
              feature={relationshipData.variable}
              values={relationshipData.x_values}
              pdpValues={relationshipData.y_values}
              yAxisTitle={axisTitles.y}
              observedValues={relationshipData.observed_values ?? undefined}
              theme={isDark ? 'dark' : 'light'}
              height={400}
            />
          )}
          {relationshipPlotType === 'ICE' && (() => {
            // Build ICE curves from the ice_lines data
            const iceLines: ICECurve[] = (relationshipData.ice_lines || []).map((line, idx) => ({
              instanceId: idx,
              values: relationshipData.x_values,
              predictions: line,
            }));
            const pdpLine: PDPLine = {
              values: relationshipData.x_values,
              predictions: relationshipData.y_values,
            };
            return (
              <ICEPlot
                feature={relationshipData.variable}
                iceLines={iceLines}
                pdpLine={pdpLine}
                showPDP={true}
                yAxisTitle={axisTitles.y}
                observedValues={relationshipData.observed_values ?? undefined}
                theme={isDark ? 'dark' : 'light'}
                height={400}
              />
            );
          })()}
          {relationshipPlotType === 'ALE' && (
            <ALEPlot
              data={{
                feature: relationshipData.variable,
                bins: relationshipData.x_values,
                aleValues: relationshipData.y_values,
              }}
              theme={isDark ? 'dark' : 'light'}
              height={400}
              showHistogram={false}
              yAxisTitle={axisTitles.y}
            />
          )}
          {rugNote && relationshipPlotType !== 'ALE' && (
            <p className="mt-2 text-xs text-[var(--text-muted)]" data-testid="relationship-rug-note">
              {rugNote}
            </p>
          )}
        </div>
      )}

      {/* Empty state */}
      {!relationshipData && !relationshipLoading && !relationshipError && (
        <div className="flex flex-col items-center justify-center py-12 text-[var(--text-muted)]">
          <GitBranch className="w-10 h-10 mb-3 opacity-40" />
          <p className="text-sm">Select a feature and plot type, then click Generate.</p>
        </div>
      )}
    </div>
  );
}
