/**
 * A forecast, What-If scenario or optimisation result inside a report.
 *
 * The tile shows the block that was copied into the report when the tile was
 * added (scenarioBlocks.ts): its facts, its table, and for a forecast its
 * chart. It reads nothing from the tabs, so the report keeps showing what the
 * analyst saw.
 */

import { useMemo } from 'react';

import type { ReportTile, TileSize } from '../../store/reportTileStore';
import { useThemeStore } from '../../store/themeStore';
import { ChartFigure } from '../charts/ChartFigure';
import { MODEBAR_MARGIN_TOP, cardPlotConfig, plotTheme } from '../charts/plotTheme';
import { deepMergeLayout } from '../charts/plotlyTheme';
import { SafePlot } from '../charts/SafePlot';
import {
  SCENARIO_LABELS,
  asScenarioBlock,
  blockFacts,
  blockNotes,
  blockTable,
  type ForecastBlock,
} from './scenarioBlocks';
import { scenarioForecastFigure } from './tileFigures';

const PLOT_HEIGHT: Record<TileSize, number> = { small: 220, medium: 260, large: 340, full: 340 };

function ForecastPlot({ block, size }: { block: ForecastBlock; size: TileSize }) {
  const isDark = useThemeStore((s) => s.theme === 'dark');
  const figure = useMemo(() => scenarioForecastFigure(block), [block]);
  const height = PLOT_HEIGHT[size];
  const layout = useMemo(
    () =>
      figure
        ? deepMergeLayout(
            {
              ...plotTheme(isDark, {
                legend: 'none',
                reducedMotion: true,
                margin: { l: 56, r: 16, t: MODEBAR_MARGIN_TOP, b: 44 },
              }),
              paper_bgcolor: 'transparent',
              plot_bgcolor: 'transparent',
              height,
            },
            figure.layout,
          )
        : null,
    [figure, isDark, height],
  );
  if (!figure || !layout) return null;
  return (
    <ChartFigure label={`${block.heldLast ? 'Scenario forecast' : 'Forecast'} chart`} summary={figure.summary}>
      <SafePlot data={figure.data} layout={layout} config={cardPlotConfig()} style={{ width: '100%', height }} />
    </ChartFigure>
  );
}

export function ScenarioTileContent({ tile }: { tile: ReportTile }) {
  const block = useMemo(() => asScenarioBlock(tile.config.scenario), [tile.config.scenario]);
  if (!block) {
    return (
      <p className="text-sm text-[var(--text-muted)]" data-testid="scenario-missing">
        This block holds no saved numbers. Remove it and add it again from the Add Tile menu.
      </p>
    );
  }
  const facts = blockFacts(block);
  const table = blockTable(block);
  const notes = blockNotes(block);
  return (
    <div className="space-y-3" data-testid="scenario-block" data-scenario-kind={block.kind}>
      <p className="text-xs font-medium uppercase tracking-wider text-[var(--text-muted)]">
        {SCENARIO_LABELS[block.kind]}
      </p>
      <dl className="grid grid-cols-1 gap-x-6 gap-y-1 text-sm sm:grid-cols-2">
        {facts.map(([label, value]) => (
          <div key={label} className="flex flex-wrap items-baseline justify-between gap-x-3">
            <dt className="text-[var(--text-secondary)]">{label}</dt>
            <dd className="break-words font-medium tabular-nums text-[var(--text-primary)]">{value}</dd>
          </div>
        ))}
      </dl>
      {block.kind === 'forecast' && <ForecastPlot block={block} size={tile.size} />}
      {table.rows.length > 0 && (
        <div className="max-h-[300px] overflow-auto">
          <table className="w-full text-xs">
            <thead>
              <tr className="border-b border-[var(--border-primary)]">
                {table.columns.map((column) => (
                  <th
                    key={column}
                    scope="col"
                    className="px-2 py-1.5 text-left font-medium uppercase tracking-wider text-[var(--text-muted)]"
                  >
                    {column}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {table.rows.map((row, i) => (
                <tr key={i} className="border-b border-[var(--border-primary)] last:border-0">
                  {row.map((cell, j) => (
                    <td key={j} className="break-words px-2 py-1.5 tabular-nums text-[var(--text-primary)]">
                      {cell}
                    </td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
      {[table.note, ...notes].filter(Boolean).map((note) => (
        <p key={note} className="text-xs leading-snug text-[var(--text-muted)]" data-testid="tile-note">
          {note}
        </p>
      ))}
    </div>
  );
}
