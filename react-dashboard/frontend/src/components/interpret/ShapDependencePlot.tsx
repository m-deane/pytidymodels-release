/**
 * SHAP Dependence Plot - Scatter plot of feature values vs SHAP values
 * Optionally colored by an interaction feature
 */

import { useState, useEffect, useMemo } from 'react';
import { SafePlot as Plot } from '../charts/SafePlot';
import { Card, CardHeader, CardContent } from '../ui/Card';
import { AlertCircle, ScatterChart } from 'lucide-react';
import { getShapDependence } from '../../api/interpret';
import type { DependencePlotData } from '../../types';
import {
  usePlotlyThemeLayout,
  deepMergeLayout,
  getPlotlyThemeTokens,
} from '../charts/plotlyTheme';
import { RelationshipLoadingSkeleton } from '../common/LoadingSkeleton';
import { ShapPooledBadge } from './ShapPooledBadge';
import { CHART_TEXT_SIZE, MODEBAR_MARGIN_TOP, cardPlotConfig } from '../charts/plotTheme';

interface ShapDependencePlotProps {
  workflowId: string;
  feature: string;
  interactionFeature?: string;
  modelId?: string;
  group?: string;
}

export function ShapDependencePlot({ workflowId, feature, interactionFeature, modelId, group }: ShapDependencePlotProps) {
  const { layout: themedLayout, themeKey } = usePlotlyThemeLayout();

  // Data-mark colours from the active theme: accent for the single-series points,
  // primary text for the colorbar labels, the zeroline token for the reference
  // line. Recompute on palette switch so marks re-theme.
  const { markColor, text, reference } = useMemo(() => {
    const t = getPlotlyThemeTokens();
    return { markColor: t.accent, text: t.text, reference: t.zeroline };
    // themeKey is the intended trigger: tokens are read off the live DOM, so the
    // palette key is what must re-run this memo on a palette switch.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [themeKey]);

  const [data, setData] = useState<DependencePlotData | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let cancelled = false;

    async function fetchData() {
      setLoading(true);
      setError(null);
      try {
        const result = await getShapDependence({
          workflow_id: workflowId,
          feature,
          interaction_feature: interactionFeature,
          model_id: modelId,
          group,
        });
        if (!cancelled) {
          setData(result);
        }
      } catch (err) {
        if (!cancelled) {
          setError(err instanceof Error ? err.message : 'Failed to load SHAP dependence plot');
        }
      } finally {
        if (!cancelled) {
          setLoading(false);
        }
      }
    }

    fetchData();
    return () => { cancelled = true; };
  }, [workflowId, feature, interactionFeature, modelId, group]);

  const renderContent = () => {
    if (loading) {
      return <RelationshipLoadingSkeleton />;
    }

    if (error) {
      return (
        <div className="flex flex-col items-center justify-center py-12 text-[var(--text-muted)]">
          <AlertCircle className="w-8 h-8 mb-3 text-[var(--destructive)]" />
          <p className="text-sm text-[var(--destructive-text)]">{error}</p>
        </div>
      );
    }

    if (!data || data.feature_values.length === 0) {
      return (
        <div className="flex flex-col items-center justify-center py-12 text-[var(--text-muted)]">
          <AlertCircle className="w-8 h-8 mb-3 opacity-50" />
          <p className="text-sm">No dependence data available</p>
        </div>
      );
    }

    const hasInteraction = data.interaction_feature && data.interaction_values && data.interaction_values.length > 0;

    const markerConfig: Partial<Plotly.PlotMarker> = hasInteraction
      ? {
          color: data.interaction_values,
          // RdBu is a DIVERGING interaction scale (semantic): it encodes the
          // signed interaction value, so it is kept and reads on every theme.
          colorscale: 'RdBu',
          reversescale: true,
          colorbar: {
            title: { text: data.interaction_feature || '', font: { size: CHART_TEXT_SIZE, color: text } },
            thickness: 12,
            len: 0.8,
            tickfont: { color: text, size: CHART_TEXT_SIZE },
          },
          size: 6,
          opacity: 0.7,
        }
      : {
          color: markColor,
          size: 6,
          opacity: 0.7,
        };

    return (
      <Plot
        data={[
          {
            x: data.feature_values,
            y: data.shap_values,
            type: 'scatter',
            mode: 'markers',
            marker: markerConfig,
            hovertemplate: `${data.feature}: %{x:.3f}<br>SHAP: %{y:.4f}<extra></extra>`,
          },
        ]}
        key={themeKey}
        layout={deepMergeLayout(themedLayout, {
          font: { size: CHART_TEXT_SIZE },
          xaxis: {
            title: data.feature,
          },
          yaxis: {
            title: 'SHAP Value',
            zeroline: true,
            zerolinecolor: reference,
            zerolinewidth: 1,
          },
          margin: { t: MODEBAR_MARGIN_TOP, b: 50, l: 60, r: hasInteraction ? 80 : 20 },
          height: 380,
          showlegend: false,
          shapes: [
            {
              type: 'line',
              x0: 0,
              x1: 1,
              xref: 'paper',
              y0: 0,
              y1: 0,
              line: { color: reference, width: 1, dash: 'dash' },
            },
          ],
        })}
        config={cardPlotConfig()}
        style={{ width: '100%' }}
      />
    );
  };

  return (
    <Card>
      <CardHeader className="flex-wrap">
        <ScatterChart className="w-4 h-4 text-[var(--accent-text)]" />
        <span className="font-semibold">SHAP Dependence</span>
        <ShapPooledBadge flags={data} group={group} />
        <span className="text-xs font-normal text-[var(--text-muted)] ml-auto min-w-0 text-right [overflow-wrap:anywhere]">
          {data?.interaction_feature ? `${feature} · colored by ${data.interaction_feature}` : feature}
        </span>
      </CardHeader>
      <CardContent className="p-2 sm:p-4">
        {renderContent()}
      </CardContent>
    </Card>
  );
}
