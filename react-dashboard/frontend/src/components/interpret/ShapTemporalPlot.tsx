/**
 * SHAP Temporal Plot - Time series of SHAP values over time
 * Stacked area chart with predictions/actuals overlay
 */

import { useState, useEffect, useMemo } from 'react';
import { SafePlot } from '../charts/SafePlot';
import { getPlotlyThemeTokens } from '../charts/plotlyTheme';
import { useOrbitalTheme } from '../../preview-orbital/theme/useOrbitalTheme';
import { Card, CardHeader, CardContent } from '../ui/Card';
import { Activity, AlertCircle } from 'lucide-react';
import { getShapTemporal } from '../../api/interpret';
import type { TemporalShapData } from '../../types';
import { ShapLoadingSkeleton } from '../common/LoadingSkeleton';
import { ShapPooledBadge } from './ShapPooledBadge';
import { pooledShapNote } from './shapPooled';
import { CHART_TEXT_SIZE, MODEBAR_MARGIN_TOP, cardPlotConfig } from '../charts/plotTheme';

interface ShapTemporalPlotProps {
  workflowId: string;
  modelId?: string;
  group?: string;
}

/** Append an alpha channel to a hex token for the stacked-area fill. Returns the
 *  raw token unchanged when it is not a 6-digit hex so the fill never breaks. */
function withAlpha(color: string, alpha: string): string {
  return /^#[0-9a-fA-F]{6}$/.test(color.trim()) ? `${color.trim()}${alpha}` : color;
}

export function ShapTemporalPlot({ workflowId, modelId, group }: ShapTemporalPlotProps) {
  // Subscribe to the active palette and re-read the live tokens keyed on it so
  // feature/overlay colours track `data-orbital-theme` switches.
  const palette = useOrbitalTheme((s) => s.theme);
  const overlay = useMemo(() => {
    const t = getPlotlyThemeTokens();
    return {
      palette,
      features: t.colorway,
      predictions: t.accent,
      actuals: t.text,
    };
  }, [palette]);

  const [data, setData] = useState<TemporalShapData | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let cancelled = false;

    async function fetchData() {
      setLoading(true);
      setError(null);
      try {
        const result = await getShapTemporal({
          workflow_id: workflowId,
          model_id: modelId,
          group,
        });
        if (!cancelled) {
          setData(result);
        }
      } catch (err) {
        if (!cancelled) {
          setError(err instanceof Error ? err.message : 'Failed to load temporal SHAP data');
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

    if (!data || data.timestamps.length === 0) {
      return (
        <div className="flex flex-col items-center justify-center py-12 text-[var(--text-muted)]">
          <AlertCircle className="w-8 h-8 mb-3 opacity-50" />
          <p className="text-sm">No temporal SHAP data available</p>
        </div>
      );
    }

    // data.values is [n_timestamps x n_features]
    // Build stacked area traces for each feature
    const traces: Plotly.Data[] = data.features.map((featureName, fi) => {
      const color = overlay.features[fi % overlay.features.length];
      return {
        x: data.timestamps,
        y: data.values.map(row => row[fi] || 0),
        type: 'scatter' as const,
        mode: 'lines' as const,
        stackgroup: 'shap',
        name: featureName,
        line: { width: 0.5, color },
        fillcolor: withAlpha(color, '80'),
        hovertemplate: `${featureName}: %{y:.4f}<extra></extra>`,
      };
    });

    // Predictions overlay on secondary y-axis
    if (data.predictions && data.predictions.length > 0) {
      traces.push({
        x: data.timestamps,
        y: data.predictions,
        type: 'scatter',
        mode: 'lines',
        name: 'Predictions',
        yaxis: 'y2',
        line: { color: overlay.predictions, width: 2 },
        hovertemplate: 'Prediction: %{y:.3f}<extra></extra>',
      });
    }

    // Actuals overlay on secondary y-axis
    if (data.actuals && data.actuals.length > 0) {
      traces.push({
        x: data.timestamps,
        y: data.actuals,
        type: 'scatter',
        mode: 'lines',
        name: 'Actuals',
        yaxis: 'y2',
        line: { color: overlay.actuals, width: 2, dash: 'dot' },
        hovertemplate: 'Actual: %{y:.3f}<extra></extra>',
      });
    }

    return (
      <SafePlot
        data={traces}
        layout={{
          font: { size: CHART_TEXT_SIZE },
          xaxis: {
            title: 'Time',
          },
          yaxis: {
            title: 'SHAP Value',
          },
          yaxis2: {
            title: 'Prediction / Actual',
            overlaying: 'y',
            side: 'right',
            gridcolor: 'transparent',
            showgrid: false,
          },
          margin: { t: MODEBAR_MARGIN_TOP, b: 60, l: 60, r: 60 },
          height: 420,
          legend: {
            orientation: 'h',
            y: -0.25,
            x: 0.5,
            xanchor: 'center',
            font: { size: CHART_TEXT_SIZE },
          },
          hovermode: 'x unified',
        }}
        config={cardPlotConfig()}
        style={{ width: '100%' }}
      />
    );
  };

  return (
    <Card>
      <CardHeader className="flex-wrap">
        <Activity className="w-4 h-4 text-[var(--accent-text)]" />
        <span className="font-semibold">SHAP Temporal Analysis</span>
        <span className="text-xs font-normal text-[var(--text-muted)]">SHAP values over time</span>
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
