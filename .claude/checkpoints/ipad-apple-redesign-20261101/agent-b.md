```json
{
  "files_touched": [
    ".claude/checkpoints/ipad-apple-redesign-20261101/agent-b.md",
    "react-dashboard/docs/ipad-apple-redesign/02-workflow-exploration-fs.md",
    "react-dashboard/docs/ipad-apple-redesign/02-workflow-exploration-fs-mocks.md"
  ],
  "status": "done",
  "l3_objective": "Deliver implementer-ready findings and redesign specs, plus portrait and landscape light and dark narrative mocks, for /workflow/data, /workflow/build, /exploration, and /feature-selection on iPad 12.9 Safari. Docs only.",
  "unresolved": []
}
```

# Agent B — workflow, exploration, feature selection

Sprint: `ipad-apple-redesign-20261101`
Surface ownership: Data upload, Build & Execute (including the sticky stepper and run dock), Data Exploration, Feature Selection, and the empty / loading / error, form, table, and Plotly patterns those four routes actually render.

## Files created

- `react-dashboard/docs/ipad-apple-redesign/02-workflow-exploration-fs.md` — findings against apple-design and redesign specs (tokens, layout, components) for every owned route, plus a P0/P1/P2 list limited to these surfaces for Agent D.
- `react-dashboard/docs/ipad-apple-redesign/02-workflow-exploration-fs-mocks.md` — narrative mocks for each owned route in portrait and landscape, light and dark, including empty, loading, and error frames.
- This checkpoint, written before the two spec files and updated once they were on disk.

## Key decisions

- Orientation, not the Tailwind `lg` (1024px) cliff, is the layout switch. iPad 12.9 portrait is ~1024 CSS pixels wide, so today’s `lg:` rules fire on the device’s short side and crush the data rail, the builder tools, and the feature-selection picker. Portrait stacks. Landscape uses the two-pane instrument layout. Charts stay stacked cards in portrait and bleed wider in landscape.
- These surfaces consume Agent A’s direction and do not redefine the shell: interruptible springs (sheet damping fraction ~0.8, response ~0.3; non-momentum UI critically damped), glass heavier on docks than on data cards, labeled navigation in both orientations, ≥44pt hit slop as advisory, vernier/instrument craft. Interactive chrome on these routes moves off fixed `--motion-*` durations onto framer springs. GSAP and the page-tab duration in `usePageTransition` stay with Agent A.
- Capability is unchanged. Column roles, NaN strategies, recipe studio, depth lens, run ledger, exploration statistics, and the feature-selection catalogue all stay. The redesign changes arrangement, materials, hit targets, and motion.

## Grounding read

`App.tsx` (route switch, Suspense skeleton, hydration banner, workflow-only Configuration button, dashboard-only Global Filter / Import / Export), `navigation/routes.ts`, `sectionSkeleton.ts`, `DataUploadSection.tsx`, `UnifiedWorkflowBuilder.tsx`, `builder/BuilderHeader.tsx`, `builder/StickyRunBar.tsx`, `builder/sections.tsx`, `recipe/RecipeStudio.tsx`, `DataExplorationTab.tsx`, `FeatureSelectionPage.tsx` and its picker, EDA, method, results, consensus, and export modules, `index.css` glass and `.run-bar` / `.builder-stepper-underline`, `usePageTransition.ts`, `SafePlot.tsx`, `EmptyState.tsx`, `SectionSkeleton.tsx`, `DataTable.tsx`. Shell files were read only to see how these routes sit; they are not rewritten here.

## Blockers

None. Shell, dashboard tabs, and the master priority / PR / redeploy plan are left for Agents A, C, and D. Later implementation must pass `npm run lint` and `npm run build` under `react-dashboard/frontend`. This run does not implement UI and does not redeploy the Space.
