/**
 * SHAP Summary Plot - Horizontal bar chart of feature importance
 * Shows features sorted by mean |SHAP value| descending
 */

import { useState, useEffect } from 'react';
import { SafePlot } from '../charts/SafePlot';
import { getPlotlySemanticColors } from '../charts/plotlyTheme';
import { useOrbitalTheme } from '../../preview-orbital/theme/useOrbitalTheme';
import { Card, CardHeader, CardContent } from '../ui/Card';
import { BarChart3, AlertCircle } from 'lucide-react';
import { getShapSummary } from '../../api/interpret';
import type { ShapSummary } from '../../types';
import { ShapLoadingSkeleton } from '../common/LoadingSkeleton';
import { ShapPooledBadge } from './ShapPooledBadge';
import { pooledShapNote } from './shapPooled';
import { MODEBAR_MARGIN_TOP, cardPlotConfig, wrapAxisLabel } from '../charts/plotTheme';

interface ShapSummaryPlotProps {
  workflowId: string;
  modelId?: string;
  group?: string;
}

export function ShapSummaryPlot({ workflowId, modelId, group }: ShapSummaryPlotProps) {
  // Subscribe to the palette so sign-coloured bars recompute on switch; chrome
  // (bg/font/grid) is supplied by SafePlot's themed layout merge.
  const palette = useOrbitalTheme((s) => s.theme);

  const [data, setData] = useState<ShapSummary | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let cancelled = false;

    async function fetchData() {
      setLoading(true);
      setError(null);
      try {
        const result = await getShapSummary({
          workflow_id: workflowId,
          model_id: modelId,
          group,
        });
        if (!cancelled) {
          setData(result);
        }
      } catch (err) {
        if (!cancelled) {
          setError(err instanceof Error ? err.message : 'Failed to load SHAP summary');
        }
      } finally {
        if (!cancelled) {
          setLoading(false);
        }
      }
    }

    fetchData();
    return () => { cancelled = true; };
  }, [workflowId, modelId, group]);

  // Sign-semantic bar colours from the active palette (read on light + dark).
  const semantic = getPlotlySemanticColors();

  const renderContent = () => {
    if (loading) {
      return <ShapLoadingSkeleton />;
    }

    if (error) {
      return (
        <div className="flex flex-col items-center justify-center py-12 text-[var(--text-muted)]">
          <AlertCircle className="w-8 h-8 mb-3 text-[var(--destructive)]" />
          <p className="text-sm text-[var(--destructive-text)]">{error}</p>
        </div>
      );
    }

    if (!data || data.feature_names.length === 0) {
      return (
        <div className="flex flex-col items-center justify-center py-12 text-[var(--text-muted)]">
          <AlertCircle className="w-8 h-8 mb-3 opacity-50" />
          <p className="text-sm">No SHAP data available</p>
        </div>
      );
    }

    // Sort features by importance descending, then reverse for plotly horizontal bar (bottom-to-top)
    const indices = data.feature_names.map((_, i) => i);
    indices.sort((a, b) => data.importance[a] - data.importance[b]);

    const sortedNames = indices.map(i => data.feature_names[i]);
    const sortedImportance = indices.map(i => data.importance[i]);

    // Determine bar color: compute mean SHAP value per feature
    // values is [n_samples x n_features], so mean over rows for each feature
    const meanShapValues = data.feature_names.map((_, fi) => {
      if (!data.values || data.values.length === 0) return 0;
      const sum = data.values.reduce((acc, row) => acc + (row[fi] || 0), 0);
      return sum / data.values.length;
    });
    const sortedMeanShap = indices.map(i => meanShapValues[i]);
    const barColors = sortedMeanShap.map(v => v >= 0 ? semantic.positive : semantic.negative);

    return (
      <SafePlot
        key={palette}
        data={[{
          x: sortedImportance,
          // Long predictor names wrap so a phone-width card keeps its bars.
          y: sortedNames.map((name) => wrapAxisLabel(name)),
          customdata: sortedNames,
          type: 'bar',
          orientation: 'h',
          marker: { color: barColors },
          hovertemplate: '%{customdata}: %{x:.4f}<extra></extra>',
        }]}
        layout={{
          xaxis: {
            title: 'Mean |SHAP Value|',
            zeroline: true,
          },
          yaxis: { automargin: true },
          margin: { t: MODEBAR_MARGIN_TOP, b: 50, l: 20, r: 20 },
          height: Math.max(300, sortedNames.length * 28),
          showlegend: false,
        }}
        config={cardPlotConfig()}
        style={{ width: '100%' }}
      />
    );
  };

  return (
    <Card>
      <CardHeader className="flex-wrap">
        <BarChart3 className="w-4 h-4 text-[var(--accent-text)]" />
        <span className="font-semibold">SHAP Feature Importance</span>
        <span className="text-xs font-normal text-[var(--text-muted)] whitespace-nowrap">mean |SHAP|</span>
        <ShapPooledBadge flags={data} group={group} />
      </CardHeader>
      <CardContent className="p-2 sm:p-4">
        {data?.pooled && (
          <p className="mb-2 text-xs text-[var(--text-muted)]">{pooledShapNote(data, group)}</p>
        )}
        {renderContent()}
      </CardContent>
    </Card>
  );
}
