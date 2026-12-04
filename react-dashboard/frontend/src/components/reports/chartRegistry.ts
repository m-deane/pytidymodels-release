/**
 * chartRegistry — formal {variant → component, sourceTab, requires} registry
 * for report-tile ↔ live-dashboard-tab parity (roadmap §2 RP-B / doc 03 B12 / B13).
 *
 * This is the single source of truth that maps every report-tile chart variant to:
 *   - `component`  : the renderer used for that variant inside a report tile.
 *                    Where a shared chart component exists (ForecastActualsChart,
 *                    CoefficientForestPlot, …) the tile renders the EXACT SAME
 *                    component as the live tab, so "one forecast picture
 *                    everywhere" holds and tiles can never drift from the tab.
 *   - `sourceTab`  : the live dashboard tab the tile mirrors. This documents the
 *                    parity contract and lets tooling/tests assert that every
 *                    variant has a home tab.
 *   - `requires`   : the data the variant needs to render. The tile resolver uses
 *                    this to decide, BEFORE constructing a component, whether to
 *                    show the shared <ChartEmptyState> instead.
 *   - `label`      : the human label used for the empty-state ("No data for …").
 *
 * ReportTile resolves each variant THROUGH this object (see ChartContent), so the
 * tile/live-tab mapping lives in one place rather than a hand-maintained switch.
 */

import type { ComponentType } from 'react';
import type { ReportTile } from '../../store/reportTileStore';
import type { ChartVariant } from '../../store/reportTileStore';

/** Props every registered tile-chart component receives. */
export interface TileChartProps {
  tile: ReportTile;
}

/**
 * Live dashboard tabs a report tile can mirror. Values match the feature tab
 * files under `features/dashboard/` so the parity contract is traceable.
 */
export type SourceTab =
  | 'DataExploration'
  | 'ModelDetails'
  | 'ModelComparison';

/**
 * Data dependencies a variant declares. The resolver checks the active result /
 * uploaded file for the presence of these before rendering the component; when a
 * required source is absent it renders <ChartEmptyState> instead of letting the
 * component fall back to its own ad-hoc placeholder.
 *
 *   - 'outputs'      : observation-level rows (actuals / fitted / residuals / date)
 *   - 'coefficients' : model coefficient rows (variable / coefficient / CI)
 *   - 'modelStats'   : model-level metric rows (test_rmse, …)
 *   - 'parsedData'   : the uploaded dataset (Data Exploration variants)
 *   - 'columnName'   : a specific column selected on the tile (distribution)
 *   - 'none'         : the component renders its own message (server-computed /
 *                      special-case), so the registry does not gate it.
 */
export type RequiredSource =
  | 'outputs'
  | 'coefficients'
  | 'modelStats'
  | 'parsedData'
  | 'columnName'
  | 'none';

export interface ChartRegistryEntry {
  /** Tile renderer for this variant. */
  component: ComponentType<TileChartProps>;
  /** The live dashboard tab this tile mirrors (parity contract). */
  sourceTab: SourceTab;
  /** Data the variant needs; empty-state is shown when any is absent. */
  requires: RequiredSource[];
  /** Human label for the empty-state ("No data for {label}"). */
  label: string;
}

/**
 * The registry itself is populated in ReportTile.tsx via {@link createChartRegistry},
 * because the variant renderers are colocated with the rest of the tile content
 * components. Keeping the *types* here (and the builder contract) lets the
 * registry stay the single typed source of truth without a circular import.
 */
export type ChartRegistry = Record<ChartVariant, ChartRegistryEntry>;

/**
 * Build a fully-typed registry. `Record<ChartVariant, …>` makes this a
 * compile-time exhaustiveness check: if a new ChartVariant is added to the union
 * but not given a registry entry, this call fails to type-check — the registry
 * can never silently miss a variant.
 */
export function createChartRegistry(entries: ChartRegistry): ChartRegistry {
  return entries;
}
