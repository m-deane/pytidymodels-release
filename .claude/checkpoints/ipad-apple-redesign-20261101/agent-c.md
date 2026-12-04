```json
{
  "files_touched": [
    ".claude/checkpoints/ipad-apple-redesign-20261101/agent-c.md",
    "react-dashboard/docs/ipad-apple-redesign/03-dashboard-tabs.md",
    "react-dashboard/docs/ipad-apple-redesign/03-dashboard-tabs-mocks.md"
  ],
  "status": "done",
  "l3_objective": "Write the iPad 12.9 Safari Apple-design findings and redesign specs for every dashboard tab and the shared data-viz, filter, and export panels. Docs only.",
  "unresolved": []
}
```

## Files

- `.claude/checkpoints/ipad-apple-redesign-20261101/agent-c.md` — this checkpoint (opened first, then completed).
- `react-dashboard/docs/ipad-apple-redesign/03-dashboard-tabs.md` — findings vs the Apple bar, redesign specs, inventory, and P0/P1/P2 for dashboard surfaces only.
- `react-dashboard/docs/ipad-apple-redesign/03-dashboard-tabs-mocks.md` — narrative wireframes for all nine routes plus shared sheets, portrait and landscape, light and dark.

## Decisions

- Layout switches on a `@container dashboard` at 900px, because iPad portrait is viewport `lg` (1024) while the labeled rail leaves only ~760px of content. Viewport `lg:` splits are the bug.
- Portrait tables become record cards; landscape tables keep a sticky identity column. Primary Plotly charts move above ranking forms, stack in portrait, and go full-bleed in landscape. One focus sheet, springs, `SafePlot` everywhere including signals.
- Page Filters / Import / Export / Clear collapse to one Actions menu in portrait. Reports keeps a separate “Export report”. No `py_*` edits and no Space redeploy. Later implementation gates: `npm run lint` and `npm run build` in `react-dashboard/frontend`.

## Blockers

None. Shell, workflow, and the master priority list were left to the other owners.
