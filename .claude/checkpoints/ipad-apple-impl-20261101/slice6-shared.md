```json
{
  "files_touched": [
    ".claude/checkpoints/ipad-apple-impl-20261101/slice6-shared.md",
    "react-dashboard/frontend/src/App.tsx",
    "react-dashboard/frontend/src/components/ErrorBoundary.tsx",
    "react-dashboard/frontend/src/components/charts/ChartFigure.tsx",
    "react-dashboard/frontend/src/components/charts/SafePlot.tsx",
    "react-dashboard/frontend/src/components/charts/__tests__/ChartFigure.test.tsx",
    "react-dashboard/frontend/src/components/charts/__tests__/sharedChartChrome.test.ts",
    "react-dashboard/frontend/src/components/charts/plotlyTheme.ts",
    "react-dashboard/frontend/src/components/common/EmptyState.tsx",
    "react-dashboard/frontend/src/components/common/LoadingSkeleton.tsx",
    "react-dashboard/frontend/src/components/common/SectionSkeleton.tsx",
    "react-dashboard/frontend/src/components/common/__tests__/SectionSkeleton.test.tsx",
    "react-dashboard/frontend/src/components/dashboard/ExportButton.tsx",
    "react-dashboard/frontend/src/components/ui/DataTable.tsx",
    "react-dashboard/frontend/src/components/ui/GuidedEmptyState.tsx",
    "react-dashboard/frontend/src/components/ui/Input.tsx",
    "react-dashboard/frontend/src/components/ui/MultiSelect.tsx",
    "react-dashboard/frontend/src/components/ui/Select.tsx",
    "react-dashboard/frontend/src/components/ui/Skeleton.tsx",
    "react-dashboard/frontend/src/components/ui/Spinner.tsx",
    "react-dashboard/frontend/src/components/ui/Switch.tsx",
    "react-dashboard/frontend/src/components/ui/__tests__/DataTable.cards.test.tsx",
    "react-dashboard/frontend/src/hooks/useChartTheme.ts",
    "react-dashboard/frontend/src/index.css",
    "react-dashboard/frontend/src/motion/CalibrationSweep.tsx",
    "react-dashboard/frontend/src/navigation/__tests__/routes.test.ts",
    "react-dashboard/frontend/src/navigation/routes.ts",
    "react-dashboard/frontend/src/sectionSkeleton.ts"
  ],
  "status": "done",
  "l3_objective": "Implement slice 6 only: shared Plotly chrome, tables, forms, empty/loading/error surfaces, a portrait Results menu for Import/Export/Clear, a CalibrationSweep with no resting hairline, and deletion of the duplicate feature-selection branch.",
  "unresolved": [
    "Merging this pull request still needs a person's confirmation.",
    "The Hugging Face Space was not deployed."
  ]
}
```

# Slice 6 — shared charts, tables, forms, status

Sprint: `ipad-apple-impl-20261101`. Branch: `cursor/ipad-slice6-shared-1fc2`. Base: `origin/main` `da40f485` (slices 1–3).

## What changed

- Plotly: `SafePlot` applies portrait legend-below, automargin, and a zero-duration redraw when reduced motion is on. `ChartFigure` bleeds in landscape and keeps a portrait legend slot. `plotlyTheme` reads `--surface` for paper and legend so light and dark differ. `useChartTheme` still uses preset tokens and the same chrome helper.
- Modebar buttons are 44px on coarse pointers and sit inside the safe area (`index.css`).
- `DataTable` uses portrait cards above four columns. Sticky headers clear the floating header unless the table scrolls inside itself. Sort and select hits use `shell-hit`.
- `Input` keeps the 16px coarse-pointer floor. `Select`, `MultiSelect`, and `Switch` grow to a 44px hit. Portrait `.form-footer` actions go full width.
- Empty states and errors use solid `--surface`. Skeletons pulse opacity only under reduced motion. Spinners hold a static ring. Suspense labels name leaderboard and reconcile.
- Portrait coarse pointers get one Results menu (Import, Export, Clear with the run count). Landscape and fine pointers keep those controls inline. The filter toggle stays beside the menu. Import still opens the existing picker.
- `CalibrationSweep` is still framer-only. It starts and ends at opacity 0, renders nothing under reduced motion, and CSS hides any resting hairline.
- `pathToLocation` no longer has a second unreachable `feature-selection` branch. The URL is unchanged.

## Checks

- `npm run lint` — exit 0 (0 errors, 38 existing warnings).
- `npm run build` (`tsc -b && vite build`) — exit 0. Vite needed `NODE_OPTIONS=--max-old-space-size=4096` after a default-heap OOM; the script itself was not changed.
- Targeted vitest: chart chrome, ChartFigure, DataTable cards, routes, section skeleton labels, useChartTheme preset, EmptyState, LoadingSkeleton.

## Left alone

Dashboard tab layouts, workflow pages, `resultBundleImport.ts` behavior, shell scrollport and drawers, Space deploy files.
