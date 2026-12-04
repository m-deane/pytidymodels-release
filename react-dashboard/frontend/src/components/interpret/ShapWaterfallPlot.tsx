/**
 * SHAP Waterfall Plot - Shows SHAP contributions for a single observation
 * Displays base_value -> feature contributions -> final prediction
 */

import { useState, useEffect } from 'react';
import { SafePlot as Plot } from '../charts/SafePlot';
import { Card, CardHeader, CardContent } from '../ui/Card';
import { Activity, AlertCircle } from 'lucide-react';
import { getShapWaterfall } from '../../api/interpret';
import type { WaterfallData } from '../../types';
import {
  deepMergeLayout,
  getPlotlyThemeTokens,
  usePlotlyThemeLayout,
} from '../charts/plotlyTheme';
import { readSemanticToken } from '../charts/semanticTokens';
import { CHART_TEXT_SIZE, MODEBAR_MARGIN_TOP, cardPlotConfig } from '../charts/plotTheme';
import { ShapLoadingSkeleton } from '../common/LoadingSkeleton';
import { useContainerWidth } from '../../hooks/useContainerWidth';
import { ShapPooledBadge } from './ShapPooledBadge';
import { NARROW_WATERFALL_WIDTH, narrowWaterfall, waterfallRows } from './shapWaterfallLayout';

interface ShapWaterfallPlotProps {
  workflowId: string;
  observationIndex: number;
  /**
   * Task 3a: human-readable label for the observation (typically its DATE).
   * Shown in the chart title instead of the bare numeric index. Falls back to
   * the index when omitted.
   */
  observationLabel?: string;
  modelId?: string;
  group?: string;
}

export function ShapWaterfallPlot({ workflowId, observationIndex, observationLabel, modelId, group }: ShapWaterfallPlotProps) {
  const { layout: themedLayout, themeKey } = usePlotlyThemeLayout();
  // Width of the card content: a narrow card draws horizontal bars.
  const { ref: contentRef, width: contentWidth } = useContainerWidth<HTMLDivElement>();

  const [data, setData] = useState<WaterfallData | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let cancelled = false;

    async function fetchData() {
      setLoading(true);
      setError(null);
      try {
        const result = await getShapWaterfall({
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
          setError(err instanceof Error ? err.message : 'Failed to load SHAP waterfall');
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

  // SHAP contribution colours are SEMANTIC (sign-carrying): positive pushes the
  // prediction up (error/red), negative pushes it down (primary/blue series),
  // base is neutral (muted text), prediction is the total (success/green). Each
  // is sourced from a per-palette token so the meaning reads on every palette.
  const semantic = {
    text: readSemanticToken('text'),
    grid: readSemanticToken('border'),
    base: readSemanticToken('textMuted'),
    positive: readSemanticToken('error'),
    negative: getPlotlyThemeTokens().colorway[0],
    total: readSemanticToken('success'),
  };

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
          <p className="text-sm">No waterfall data available</p>
        </div>
      );
    }

    // Base value first, features by |SHAP| descending, prediction last.
    const narrow = contentWidth > 0 && contentWidth < NARROW_WATERFALL_WIDTH;
    const rows = waterfallRows(data, narrow);
    const labels = rows.map((r) => r.label);
    const measures = rows.map((r) => r.measure);
    const values = rows.map((r) => r.value);
    const textValues = rows.map((r) => r.text);
    const markers = {
      connector: { line: { color: semantic.grid, width: 1 } },
      increasing: { marker: { color: semantic.positive } },
      decreasing: { marker: { color: semantic.negative } },
      totals: { marker: { color: semantic.total } },
    };

    if (narrow) {
      // Phone width: one row per bar, its label and value on the line above.
      const geometry = narrowWaterfall(rows, contentWidth, semantic.text);
      return (
        <Plot
          key={`${themeKey}-narrow`}
          data={[{
            type: 'waterfall' as const,
            orientation: 'h' as const,
            y: geometry.positions,
            x: values,
            measure: measures,
            width: geometry.barWidth,
            text: labels,
            textposition: 'none',
            hoverinfo: 'text+delta+final',
            ...markers,
          } as Plotly.Data]}
          layout={deepMergeLayout(themedLayout, {
            font: { size: CHART_TEXT_SIZE },
            xaxis: {
              automargin: true,
              nticks: 5,
              tickfont: { color: semantic.text, size: CHART_TEXT_SIZE },
            } as Partial<Plotly.LayoutAxis>,
            yaxis: {
              range: geometry.yRange,
              showticklabels: false,
              showgrid: false,
              zeroline: false,
              fixedrange: true,
            } as Partial<Plotly.LayoutAxis>,
            annotations: geometry.annotations as Plotly.Layout['annotations'],
            margin: geometry.margin,
            height: geometry.height,
            showlegend: false,
          })}
          config={cardPlotConfig()}
          style={{ width: '100%' }}
        />
      );
    }

    return (
      <Plot
        key={themeKey}
        data={[{
          type: 'waterfall' as const,
          orientation: 'v' as const,
          x: labels,
          y: values,
          measure: measures,
          text: textValues,
          textposition: 'outside',
          textfont: { color: semantic.text, size: CHART_TEXT_SIZE },
          ...markers,
        } as Plotly.Data]}
        layout={deepMergeLayout(themedLayout, {
          font: { size: CHART_TEXT_SIZE },
          xaxis: {
            tickangle: -45,
            automargin: true,
            // Task 3b: the feature labels were too small to read — bump the
            // tick font size and give the bottom margin extra room.
            tickfont: { color: semantic.text, size: 13 },
          },
          yaxis: {
            title: 'SHAP Value',
          },
          margin: { t: MODEBAR_MARGIN_TOP, b: 160, l: 60, r: 20 },
          height: 460,
          showlegend: false,
        })}
        config={cardPlotConfig()}
        style={{ width: '100%' }}
      />
    );
  };

  return (
    <Card>
      <CardHeader className="flex-wrap">
        <Activity className="w-4 h-4 text-[var(--accent-text)]" />
        <span className="font-semibold">SHAP Waterfall</span>
        <ShapPooledBadge flags={data} group={group} />
        {/* Task 3a: the observation's DATE (or label) rather than the raw index. */}
        <span className="text-xs font-normal text-[var(--text-muted)] ml-auto">
          {observationLabel ?? `Observation ${observationIndex}`}
        </span>
      </CardHeader>
      <CardContent className="p-2 sm:p-4">
        <div ref={contentRef}>{renderContent()}</div>
      </CardContent>
    </Card>
  );
}
