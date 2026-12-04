/** Chart catalogues shared by the signals and as-of panels. Kept out of the component module so that file only exports components. */

export const SIGNAL_CHART_KINDS: ReadonlyArray<{ kind: string; label: string }> = [
  { kind: 'divergence_heatmap', label: 'Divergence by timeline cutoff and horizon' },
  { kind: 'divergence_timeseries', label: 'Divergence over time' },
  { kind: 'divergence_distribution', label: 'Divergence distribution' },
  { kind: 'coverage_heatmap', label: 'Data coverage' },
];

/** `empty` is the text shown when the server's figure for that kind has no traces. */
export const ASOF_CHART_KINDS: ReadonlyArray<{ kind: string; label: string; empty?: string }> = [
  { kind: 'error_by_horizon', label: 'Error by months ahead' },
  { kind: 'direction_by_horizon', label: 'Direction hit rate by months ahead' },
  { kind: 'divergence_paths', label: 'Divergence paths to settlement' },
  { kind: 'convergence_paths', label: 'Convergence to settlement' },
  { kind: 'ic_by_horizon', label: 'Signal IC by entry horizon' },
  { kind: 'hit_rate_by_horizon', label: 'Convergence hit rate by entry horizon' },
  { kind: 'equity_curve', label: 'Equity curve', empty: 'No trades to plot' },
  { kind: 'drawdown', label: 'Drawdown', empty: 'No trades to plot' },
];

/** Chart list for a dataset: the server's kinds when it sent any, else the built-in list. */
export function resolveChartKinds(serverKinds?: readonly string[] | null): Array<{ kind: string; label: string }> {
  if (!serverKinds || serverKinds.length === 0) return [...SIGNAL_CHART_KINDS];
  const known = new Map(SIGNAL_CHART_KINDS.map((k) => [k.kind, k.label]));
  return serverKinds.map((kind) => ({
    kind,
    label: known.get(kind) ?? kind.replace(/_/g, ' ').replace(/^./, (c) => c.toUpperCase()),
  }));
}
