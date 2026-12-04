```json
{
  "files_touched": [
    ".claude/checkpoints/ipad-apple-impl-20261101/slice5-dashboard.md",
    "react-dashboard/frontend/src/features/dashboard/ModelDetailsTab.tsx",
    "react-dashboard/frontend/src/features/dashboard/ModelComparisonTabNew.tsx",
    "react-dashboard/frontend/src/features/dashboard/model-comparison/ModelSummaryTable.tsx",
    "react-dashboard/frontend/src/features/dashboard/model-comparison/__tests__/ModelSummaryTable.virtualization.test.tsx",
    "react-dashboard/frontend/src/features/leaderboard/ModelLeaderboard.tsx",
    "react-dashboard/frontend/src/features/leaderboard/__tests__/leaderboardScoringUI.test.tsx",
    "react-dashboard/frontend/src/features/tuning/components/TuningExplorer.tsx",
    "react-dashboard/frontend/src/features/dashboard/ForecastTab.tsx",
    "react-dashboard/frontend/src/components/charts/ForecastActualsChart.tsx",
    "react-dashboard/frontend/src/components/charts/ForecastComponentsChart.tsx",
    "react-dashboard/frontend/src/components/charts/__tests__/ForecastActualsChart.test.tsx",
    "react-dashboard/frontend/src/components/dashboard/whatif/FeatureSlider.tsx",
    "react-dashboard/frontend/src/components/dashboard/whatif/WhatIfPanel.tsx",
    "react-dashboard/frontend/src/components/dashboard/whatif/WaterfallChart.tsx",
    "react-dashboard/frontend/src/components/dashboard/whatif/OptimisePanel.tsx",
    "react-dashboard/frontend/src/components/dashboard/whatif/SensitivityPanel.tsx",
    "react-dashboard/frontend/src/features/dashboard/ReconcileTab.tsx",
    "react-dashboard/frontend/src/components/dashboard/reconcile/ReconcilePanel.tsx",
    "react-dashboard/frontend/src/features/dashboard/ReportsTab.tsx",
    "react-dashboard/frontend/src/features/dashboard/SignalsTab.tsx",
    "react-dashboard/frontend/src/features/dashboard/SignalsCharts.tsx"
  ],
  "status": "done",
  "l3_objective": "Implement slice 5 only (P1-7 through P1-14): portrait stack and landscape full-bleed layouts for all nine dashboard routes on iPad 12.9, using ipad.css helpers and floating-header sticky offsets, without editing slice 4, slice 6, or deploy.",
  "unresolved": []
}
```

## Files

- `ModelDetailsTab.tsx` — portrait stacks the 12-column info/chart grid, filters, residual 2×2, and SHAP grid. Landscape bleeds the residual grid and the coefficient forest wrapper. Plot roots stay mounted for PDF capture.
- `ModelComparisonTabNew.tsx` / `ModelSummaryTable.tsx` — small multiples stack in portrait and bleed in landscape. Rank cards show in portrait at any width via a component style; the table stays mounted.
- `ModelLeaderboard.tsx` — same `.rank-cards` / `.rank-table` pattern. Header sticks at `top: var(--chrome-header)`.
- `TuningExplorer.tsx` — portrait stacks the header and best/worst pair. Chart and parallel plot bleed in landscape. Trial `thead` sticks under the floating header.
- `ForecastTab.tsx` plus `ForecastActualsChart.tsx` / `ForecastComponentsChart.tsx` — portrait control grid and existing bottom legends. Landscape control rail beside a full-bleed plot. `ForecastPanel` is unchanged.
- What-if: `WhatIfPanel` stacks the slider/prediction grid in portrait. `WaterfallChart` bleeds in landscape. `FeatureSlider` uses `shell-hit`. Optimise and Sensitivity stay after the waterfall; their control rows stack.
- `ReconcilePanel.tsx` — portrait one column; landscape `minmax(0,340px) / 1fr` split. Series rows become cards in portrait.
- `ReportsTab.tsx` — portrait document column (`max-width: 720px`) forces nested grids to one column. Export label reads “Export report”.
- `SignalsTab.tsx` / `SignalsCharts.tsx` — form and figure grids stack in portrait; chart grids bleed in landscape. Warning and run colors use theme tokens.

`WhatIfTab.tsx` is a re-export and was not edited.

## Decisions

- Portrait overrides use unlayered `.ipad-portrait-stack` (and a local `!important` rank-card style) so they beat Tailwind `lg:` at 1024px. `index.css` and `ipad.css` were not edited.
- Rank cards reuse comparison markup on the leaderboard. Desirability text stays in the table so the `0.900` query is not duplicated.
- Chart capture keeps `.js-plotly-plot` in place. Bleed is a class on `ChartFigure` or a wrapper, not a remount.
- Tuning view mode stays a chart-or-table toggle. Signals multi-select height stays `h-24`. Eyebrows stay with slice 3 (`PlateEyebrow`); this slice does not edit `App.tsx`.
- Shared `SafePlot`, `DataTable`, forms, Results menu, and `routes.ts` stay for slice 6.

## Blockers

None. Lint and build are the PR gate. Do not merge until a person confirms.
