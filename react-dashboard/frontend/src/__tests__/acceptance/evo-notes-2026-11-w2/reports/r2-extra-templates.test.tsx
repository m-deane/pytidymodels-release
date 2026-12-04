/**
 * R2 (Reports tab): more ready-made templates.
 *
 * Today the gallery has eight templates besides the blank one. None of them
 * is built for a grouped run (no template carries a group filter), and several
 * tiles the tab can already draw are not part of any template, so the only way
 * to reach them is to add a tile by hand and change its type:
 *   charts - Residuals vs Fitted, ACF Plot, Feature Importance;
 *   tables - Residuals Table, Feature Importance.
 */
import { beforeEach, describe, expect, it } from 'vitest';
import {
  TEMPLATE_GALLERY,
  useReportTileStore,
  type ReportTile,
  type TemplateName,
} from '../../../../store/reportTileStore';

/** The tiles each gallery template creates. */
function tilesByTemplate(): Map<TemplateName, ReportTile[]> {
  const out = new Map<TemplateName, ReportTile[]>();
  for (const { name } of TEMPLATE_GALLERY) {
    useReportTileStore.getState().applyTemplate(name);
    out.set(name, [...useReportTileStore.getState().tiles]);
  }
  return out;
}

const allTiles = () => [...tilesByTemplate().values()].flat();

describe('R2 report templates', () => {
  beforeEach(() => {
    useReportTileStore.getState().applyTemplate('blank');
  });

  it('offers at least three templates more than the eight it has today', () => {
    const readyMade = TEMPLATE_GALLERY.filter((t) => t.name !== 'blank');
    expect(readyMade.length).toBeGreaterThanOrEqual(11);
    // Every card is distinguishable.
    expect(new Set(readyMade.map((t) => t.label)).size).toBe(readyMade.length);
  });

  it('has a template for a grouped run, with a group filter on it', () => {
    const grouped = [...tilesByTemplate().entries()].filter(([, tiles]) =>
      tiles.some((t) => t.type === 'filter' && t.config.filterType === 'group'),
    );
    expect(grouped.map(([name]) => name)).not.toEqual([]);
  });

  it('puts the residual-diagnostic and driver tiles on a template', () => {
    const tiles = allTiles();
    const charts = new Set(tiles.filter((t) => t.type === 'chart').map((t) => t.config.chartVariant));
    const tables = new Set(tiles.filter((t) => t.type === 'table').map((t) => t.config.tableVariant));
    const missingCharts = ['residuals_vs_fitted', 'acf_plot', 'feature_importance'].filter(
      (variant) => !charts.has(variant as never),
    );
    const missingTables = ['residuals_table', 'feature_importance'].filter(
      (variant) => !tables.has(variant as never),
    );
    expect({ charts: missingCharts, tables: missingTables }).toEqual({ charts: [], tables: [] });
  });

  it('states on every card the number of tiles the template creates', () => {
    const created = tilesByTemplate();
    for (const card of TEMPLATE_GALLERY) {
      expect(created.get(card.name)?.length, card.label).toBe(card.tileCount);
    }
  });
});
