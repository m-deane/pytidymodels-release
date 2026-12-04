/**
 * SHAP Force Plot - Horizontal stacked bar showing positive/negative feature pushes
 * Red segments push prediction up, blue push down, centered at base_value.
 *
 * Palette chrome (paper/plot background, font, axis grid/zero/line colours) comes
 * from the central bridge through SafePlot. The red/blue contribution colours and
 * the amber base / emerald f(x) markers are semantically required (they encode the
 * sign of each SHAP push and the base/prediction anchors) and are mid-tone hues
 * that read on both light and dark palettes, so they are kept literal.
 */

import { useState, useEffect } from 'react';
import { SafePlot } from '../charts/SafePlot';
import { Card, CardHeader, CardContent } from '../ui/Card';
import { TrendingUp, AlertCircle } from 'lucide-react';
import { getShapForce } from '../../api/interpret';
import type { ForcePlotData } from '../../types';
import { ShapLoadingSkeleton } from '../common/LoadingSkeleton';
import { ShapPooledBadge } from './ShapPooledBadge';
import { CHART_TEXT_SIZE, cardPlotConfig } from '../charts/plotTheme';

interface ShapForcePlotProps {
  workflowId: string;
  observationIndex: number;
  modelId?: string;
  group?: string;
}

export function ShapForcePlot({ workflowId, observationIndex, modelId, group }: ShapForcePlotProps) {
  const [data, setData] = useState<ForcePlotData | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let cancelled = false;

    async function fetchData() {
      setLoading(true);
      setError(null);
      try {
        const result = await getShapForce({
          workflow_id: workflowId,
          observation_index: observationIndex,
          model_id: modelId,
          group,
        });
        if (!cancelled) {
          setData(result);
        }
      } catch (err) {
        if (!cancelled) {
          setError(err instanceof Error ? err.message : 'Failed to load SHAP force plot');
        }
      } finally {
        if (!cancelled) {
          setLoading(false);
        }
      }
    }

    fetchData();
    return () => { cancelled = true; };
  }, [workflowId, observationIndex, modelId, group]);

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

    if (!data || data.features.length === 0) {
      return (
        <div className="flex flex-col items-center justify-center py-12 text-[var(--text-muted)]">
          <AlertCircle className="w-8 h-8 mb-3 opacity-50" />
          <p className="text-sm">No force plot data available</p>
        </div>
      );
    }

    // Separate positive and negative contributions, sorted by magnitude
    const positiveIndices = data.features
      .map((_, i) => i)
      .filter(i => data.values[i] > 0)
      .sort((a, b) => data.values[b] - data.values[a]);

    const negativeIndices = data.features
      .map((_, i) => i)
      .filter(i => data.values[i] < 0)
      .sort((a, b) => data.values[a] - data.values[b]);

    // Build stacked bars: each feature is a bar segment at y=0
    const traces: Plotly.Data[] = [];

    // Positive contributions (red, push prediction up)
    for (const idx of positiveIndices) {
      traces.push({
        x: [data.values[idx]],
        y: ['Prediction'],
        type: 'bar',
        orientation: 'h',
        name: `${data.features[idx]} = ${data.feature_values[idx].toFixed(2)}`,
        marker: { color: '#ef4444' },
        hovertemplate: `${data.features[idx]}: +${data.values[idx].toFixed(4)}<extra></extra>`,
        showlegend: true,
      });
    }

    // Negative contributions (blue, push prediction down)
    for (const idx of negativeIndices) {
      traces.push({
        x: [data.values[idx]],
        y: ['Prediction'],
        type: 'bar',
        orientation: 'h',
        name: `${data.features[idx]} = ${data.feature_values[idx].toFixed(2)}`,
        marker: { color: '#3b82f6' },
        hovertemplate: `${data.features[idx]}: ${data.values[idx].toFixed(4)}<extra></extra>`,
        showlegend: true,
      });
    }

    return (
      <div>
        <div className="flex justify-between items-center mb-2 px-2">
          <div className="text-xs text-[var(--text-muted)]">
            Base value: <span className="font-mono font-bold">{data.base_value.toFixed(3)}</span>
          </div>
          <div className="text-xs text-[var(--text-muted)]">
            Prediction: <span className="font-mono font-bold text-[var(--success-text)]">{data.prediction.toFixed(3)}</span>
          </div>
        </div>
        <SafePlot
          data={traces}
          layout={{
            font: { size: CHART_TEXT_SIZE },
            barmode: 'relative',
            xaxis: {
              title: 'SHAP Value',
              zeroline: true,
              zerolinewidth: 2,
            },
            yaxis: {
              visible: false,
            },
            // The top margin holds the modebar row and, below it, the
            // Base / f(x) labels.
            margin: { t: 52, b: 50, l: 20, r: 20 },
            height: 220,
            legend: {
              orientation: 'h',
              y: -0.6,
              x: 0.5,
              xanchor: 'center',
              font: { size: CHART_TEXT_SIZE },
            },
            shapes: [
              {
                type: 'line',
                x0: data.base_value,
                x1: data.base_value,
                y0: -0.5,
                y1: 0.5,
                yref: 'paper',
                line: { color: '#f59e0b', width: 2, dash: 'dot' },
              },
            ],
            annotations: [
              {
                x: data.base_value,
                y: 1.05,
                yref: 'paper',
                text: `Base: ${data.base_value.toFixed(2)}`,
                showarrow: false,
                font: { color: '#f59e0b', size: CHART_TEXT_SIZE },
              },
              {
                x: data.prediction,
                y: 1.05,
                yref: 'paper',
                text: `f(x) = ${data.prediction.toFixed(2)}`,
                showarrow: false,
                font: { color: '#10b981', size: CHART_TEXT_SIZE },
              },
            ],
          }}
          config={cardPlotConfig()}
          style={{ width: '100%' }}
        />{/* SafePlot supplies palette chrome; semantic SHAP colours kept literal */}
        <div className="flex justify-center gap-6 mt-2 text-xs text-[var(--text-muted)]">
          {/* Legend swatches mirror the literal SHAP sign-encoding bar colours
              above (red = pushes up, blue = pushes down). This is a fixed
              diverging sign pair, kept in lockstep with the Plotly marker hexes
              so the key matches the chart on every palette. */}
          <div className="flex items-center gap-1.5">
            <div className="w-3 h-3 rounded-sm" style={{ backgroundColor: '#ef4444' }} />
            <span>Pushes prediction higher</span>
          </div>
          <div className="flex items-center gap-1.5">
            <div className="w-3 h-3 rounded-sm" style={{ backgroundColor: '#3b82f6' }} />
            <span>Pushes prediction lower</span>
          </div>
        </div>
      </div>
    );
  };

  return (
    <Card>
      <CardHeader className="flex-wrap">
        <TrendingUp className="w-4 h-4 text-[var(--accent-text)]" />
        <span className="font-semibold">SHAP Force Plot</span>
        <ShapPooledBadge flags={data} group={group} />
        <span className="text-xs text-[var(--text-muted)] ml-auto">Observation {observationIndex}</span>
      </CardHeader>
      <CardContent>
        {renderContent()}
      </CardContent>
    </Card>
  );
}
