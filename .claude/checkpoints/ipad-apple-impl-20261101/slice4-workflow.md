```json
{
  "files_touched": [
    ".claude/checkpoints/ipad-apple-impl-20261101/slice4-workflow.md",
    "react-dashboard/frontend/src/features/workflow/DataUploadSection.tsx",
    "react-dashboard/frontend/src/features/workflow/UnifiedWorkflowBuilder.tsx",
    "react-dashboard/frontend/src/features/workflow/builder/BuilderHeader.tsx",
    "react-dashboard/frontend/src/features/workflow/builder/StickyRunBar.tsx",
    "react-dashboard/frontend/src/features/workflow/builder/sections.tsx",
    "react-dashboard/frontend/src/features/workflow/__tests__/builderHeader.test.tsx",
    "react-dashboard/frontend/src/index.css",
    "react-dashboard/frontend/src/features/dashboard/DataExplorationTab.tsx",
    "react-dashboard/frontend/src/features/featureSelection/FeatureSelectionPage.tsx",
    "react-dashboard/frontend/src/features/featureSelection/ResultsTable.tsx",
    "react-dashboard/frontend/src/features/featureSelection/__tests__/FeatureSelectionPage.header.test.tsx",
    "react-dashboard/frontend/src/features/featureSelection/__tests__/ResultsTable.test.tsx"
  ],
  "status": "done",
  "l3_objective": "iPad portrait and landscape layouts for /workflow/data, /workflow/build, /exploration, and /feature-selection (P1-3 through P1-6), using existing ipad.css helpers, without shell, dashboard-tab, or deploy changes.",
  "unresolved": [
    "Data preview remains Modal size=fullscreen; drag-dismiss sheet is out of slice (Modal.tsx).",
    "Scatter axis controls stay in the card body (stacked in portrait). Title sits in the landscape rail.",
    "MethodPicker.tsx was not edited. 44pt method rows are coarse-pointer CSS on FeatureSelectionPage; the checkbox glyph is 44px on coarse pointers.",
    "GROUP_COLORS hex values remain. Series-token swap is outside the file plan.",
    "RecipeStudio still uses lg. TrainTestSplitPanel keeps a private scroll helper defaulting to 120px.",
    "Stepper underline is still a CSS transition, not a framer spring.",
    "Time-series facet inner Plot layouts are not wrapped in stillChart.",
    "No iPad Safari visual pass. No deploy. Vite build on this VM needed NODE_OPTIONS=--max-old-space-size=8192 after a default-heap OOM."
  ]
}
```

# Slice 4 — workflow, exploration, feature selection

Sprint: `ipad-apple-impl-20261101`
Routes: `/workflow/data`, `/workflow/build`, `/exploration`, `/feature-selection` (P1-3 … P1-6).

## What landed

- Data upload stacks in portrait (upload, then preview, then profile). Landscape at ≥1024 uses a 280px upload rail with preview beside the column profile. Coarse-pointer file and role controls use `shell-hit`.
- Builder is one column in portrait, including iPad 12.9 at ~1024px. Landscape keeps the code split. The stepper sticks at `top: var(--chrome-header)`. Pills are 44pt via `shell-hit` on coarse pointers only. Depth words stay spelled. Required N/3 stays visible. `scrollMainToSection` and the scroll-spy share `builderScrollOffset()` (floating header plus measured stepper).
- The run dock keeps a single sticky bottom. `.run-bar` adds `env(safe-area-inset-bottom)` so it clears the home indicator without a second top stick.
- Exploration stacks in portrait and bleeds in landscape. Legends sit below the chart in portrait. Chart cards use a control rail at landscape ≥1024. Correlation height is capped at 70vh. Reduced motion sets Plotly `transition.duration` to 0.
- Feature selection uses a 320px landscape split and stacks in portrait. Method rows and the run control meet 44pt on coarse pointers. The results table stays one `<table>` and becomes cards in portrait ≥744px via `.fs-results-responsive`. The page h2 stays “Feature selection”.

## Verification

From `react-dashboard/frontend`: `npm run lint` exited 0 (pre-existing warnings, no new errors). `npm run build` (`tsc -b && vite build`) exited 0 with `NODE_OPTIONS=--max-old-space-size=8192` after a default-heap Vite OOM on this VM. Companion tests: `builderHeader.test.tsx`, `FeatureSelectionPage.header.test.tsx`, `ResultsTable.test.tsx`, `unifiedBuilderLedger.test.tsx`.

## Out of slice

Dashboard tabs, SafePlot, DataTable, App.tsx shell chrome, `theme/ipad.css`, `py_*`, and Space deploy.
