/**
 * Results charts for the Feature Selection page.
 *
 * - SelectionHeatmap: kept / dropped for every ok method and candidate column;
 *   a method that kept everything as a fallback (no vote) gets a third, neutral
 *   cell colour, a "(no vote)" label and a key entry.
 * - StabilityHeatmap: share of stability folds in which each method kept each column.
 * - ScoreChart: one method's scores by column, strongest first. Kept bars are
 *   solid and dropped bars hatched, and the word kept or dropped stands beside
 *   each bar, so the two never rely on colour alone.
 *
 * Every value comes from the run response; nothing is computed beyond reshaping it.
 * Each chart measures its own width: long tick labels are shortened to fit (the
 * hover text keeps the full name), and on a narrow chart the colour bar sits
 * under the plot instead of beside it.
 *
 * Every chart's height is set on the plot element as well as in the layout.
 * Plotly's resize handler drops layout.height when the layout has no width and
 * then takes the element's own height, which would be 0 in an auto-height card.
 */

import { SafePlot } from '../../components/charts/SafePlot';
import { getPlotlySemanticColors, getPlotlyThemeTokens } from '../../components/charts/plotlyTheme';
import { useContainerWidth } from '../../hooks/useContainerWidth';
import type { ConsensusRow, MethodResult, StabilityRow } from '../../api/featureSelection';
import {
  barPlotWidth,
  chartableScores,
  fitAxisLabels,
  fitAxisTitle,
  NARROW_CHART_WIDTH,
  labelCharBudget,
  orderScores,
  planMethodColumnHeatmap,
  scoreTitle,
  selectionMatrix,
  stabilityMatrix,
  VERDICT_MARGIN_PX,
  verdictDomainEnd,
  type MethodColumnMatrix,
} from './helpers';

const PLOT_CONFIG = { displayModeBar: false, responsive: true } as const;

/** Sequential scale from the palette's gridline tone (0) to its accent colour (1). */
function sequentialScale(): [number, string][] {
  const tokens = getPlotlyThemeTokens();
  return [
    [0, tokens.grid],
    [1, tokens.accent],
  ];
}

interface HeatmapProps extends MethodColumnMatrix {
  testId: string;
  /** Colour bar title; omitted hides the colour bar (a two-value chart explains itself). */
  colorbarTitle?: string;
  /** Colour scale; the sequential grid-to-accent scale when omitted. */
  colorscale?: [number, string][];
}

/**
 * One method x column heatmap on a fixed 0-1 range. Candidate columns run down
 * the y axis (long names stay horizontal and readable), methods across the top.
 */
export function MethodColumnHeatmap({ methods, columns, z, text, testId, colorbarTitle, colorscale }: HeatmapProps) {
  const { ref, width } = useContainerWidth<HTMLDivElement>();
  if (methods.length === 0 || columns.length === 0) return null;
  // Plotly draws the first y row at the bottom, so the rows are reversed to put
  // the first column (most consensus votes) at the top. zPlot[row][col] is
  // column `row`, method `col`.
  const rows = columns.map((_, j) => j).reverse();
  const yLabels = rows.map((j) => columns[j]);
  const plan = planMethodColumnHeatmap(width, methods, yLabels, colorbarTitle);
  return (
    <div data-testid={testId} ref={ref} className="min-w-0">
      <SafePlot
        data={[
          {
            type: 'heatmap',
            x: methods,
            y: yLabels,
            z: rows.map((j) => methods.map((_, i) => z[i][j])),
            text: rows.map((j) => methods.map((_, i) => text[i][j])),
            zmin: 0,
            zmax: 1,
            colorscale: colorscale ?? sequentialScale(),
            xgap: 1,
            ygap: 1,
            showscale: plan.colorbar !== null,
            ...(plan.colorbar ? { colorbar: plan.colorbar } : {}),
            hovertemplate: '%{x}<br>%{y}: %{text}<extra></extra>',
          },
        ]}
        layout={{
          margin: { l: 10, r: 10, t: 10, b: plan.marginBottom },
          height: plan.height,
          xaxis: {
            automargin: true,
            side: 'top',
            ...plan.x.axis,
            ...(plan.x.tickangle !== undefined ? { tickangle: plan.x.tickangle } : {}),
          },
          yaxis: { automargin: true, ...plan.y.axis },
        }}
        config={PLOT_CONFIG}
        style={{ width: '100%', height: plan.height }}
        useResizeHandler
      />
    </div>
  );
}

export function SelectionHeatmap({
  results,
  candidates,
  consensus,
}: {
  results: MethodResult[];
  candidates: string[];
  consensus: ConsensusRow[];
}) {
  // Kept is 1 (accent), dropped is 0 and a no-vote method's cells sit between
  // them in a neutral tone; the key under the chart names all three, so no colour bar.
  const { hasNoVote, ...matrix } = selectionMatrix(results, candidates, consensus);
  const tokens = getPlotlyThemeTokens();
  const colorscale: [number, string][] = [
    [0, tokens.grid],
    [0.25, tokens.grid],
    [0.25, tokens.textMuted],
    [0.75, tokens.textMuted],
    [0.75, tokens.accent],
    [1, tokens.accent],
  ];
  const swatch = 'inline-block h-2.5 w-2.5 rounded-sm border border-[var(--border-primary)] align-middle';
  return (
    <div className="min-w-0">
      <MethodColumnHeatmap {...matrix} colorscale={colorscale} testId="fs-selection-heatmap" />
      <p
        data-testid="fs-selection-heatmap-key"
        className="mt-1 flex flex-wrap items-center gap-x-4 gap-y-1 text-[0.6875rem] text-[var(--text-muted)]"
      >
        <span>
          <span aria-hidden="true" className={`${swatch} bg-[var(--accent-text)]`} /> kept
        </span>
        <span>
          <span aria-hidden="true" className={`${swatch} bg-[var(--graticule,var(--border))]`} /> dropped
        </span>
        {hasNoVote && (
          <span data-testid="fs-selection-heatmap-no-vote">
            <span aria-hidden="true" className={`${swatch} bg-[var(--on-surface-muted)]`} /> no vote: the method
            kept every column as a fallback, so it is not a selection and is left out of the consensus
          </span>
        )}
      </p>
    </div>
  );
}

export function StabilityHeatmap({
  stability,
  candidates,
}: {
  stability: StabilityRow[];
  candidates: string[];
}) {
  const matrix = stabilityMatrix(stability, candidates);
  return <MethodColumnHeatmap {...matrix} testId="fs-stability-heatmap" colorbarTitle="share of folds" />;
}

/**
 * Horizontal bars of one method's scores by column, the strongest column at
 * the top. Kept and dropped differ in three ways: colour, fill (solid or
 * hatched) and the word beside each bar.
 */
export function ScoreChart({ result, className }: { result: MethodResult; className?: string }) {
  const { ref, width } = useContainerWidth<HTMLDivElement>();
  const rows = orderScores(chartableScores(result), result.score_direction);
  if (rows.length === 0) return null;
  const kept = new Set(result.kept);
  const colors = getPlotlySemanticColors();
  // Plotly draws the first bar at the bottom, so the strongest column goes last.
  const ordered = [...rows].reverse();
  // The verdict words take the right margin, so the labels and the bars share
  // what is left; on a phone the labels give way first, to keep the bars readable.
  const inner = width > 0 ? Math.max(0, width - VERDICT_MARGIN_PX) : width;
  const labels = fitAxisLabels(
    ordered.map((r) => r.column),
    labelCharBudget(inner, width > 0 && width < NARROW_CHART_WIDTH ? 0.34 : 0.45),
  );
  const height = Math.min(480, Math.max(160, rows.length * 20 + 60));
  const title = fitAxisTitle(scoreTitle(result), barPlotWidth(inner, labels.px), result.score_label ?? 'score');
  const domainEnd = verdictDomainEnd(width, labels.px);
  const verdicts = ordered.map((r) => (kept.has(r.column) ? 'kept' : 'dropped'));
  // marker.pattern is a Plotly bar attribute that the bundled typings leave out.
  const marker: Record<string, unknown> = {
    color: ordered.map((r) => (kept.has(r.column) ? colors.positive : colors.neutral)),
    pattern: { shape: verdicts.map((v) => (v === 'kept' ? '' : '/')), solidity: 0.35 },
  };
  return (
    <div className={`min-w-0 ${className ?? ''}`}>
      <div data-testid="fs-score-chart" ref={ref} className="min-w-0">
        <SafePlot
          data={[
            {
              type: 'bar',
              orientation: 'h',
              x: ordered.map((r) => r.score),
              y: ordered.map((r) => r.column),
              marker,
              customdata: verdicts,
              hovertemplate: '%{y}: %{x:.4g} (%{customdata})<extra></extra>',
            },
          ]}
          layout={{
            // The bars end short of the plot area's right edge; the gap holds
            // one word per bar, kept or dropped, right-aligned to that edge.
            margin: { l: 10, r: 10, t: 10, b: 30 },
            height,
            xaxis: { title: { text: title }, automargin: true, domain: [0, domainEnd] },
            yaxis: { automargin: true, ...labels.axis },
            annotations: ordered.map((r, i) => ({
              xref: 'paper',
              x: 1,
              xanchor: 'right',
              xshift: 0,
              yref: 'y',
              y: r.column,
              text: verdicts[i],
              showarrow: false,
              font: { size: 11 },
            })),
          }}
          config={PLOT_CONFIG}
          style={{ width: '100%', height }}
          useResizeHandler
        />
      </div>
      <p data-testid="fs-score-chart-key" className="mt-1 text-[0.6875rem] text-[var(--text-muted)]">
        Solid bars are kept columns, hatched bars are dropped columns; the word beside each bar says which.
      </p>
    </div>
  );
}
