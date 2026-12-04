# Frontend Folder Convention

**Status:** adopted 2026-04-19 (PoC).
**Scope:** `react-dashboard/frontend/src/`.

## Rule of thumb

- `features/<name>/` holds everything owned by a single product feature.
  - `features/<name>/<PageName>.tsx` — the top-level page component
    (`UnifiedWorkflowBuilder.tsx`, `ModelDetailsTab.tsx`, etc.).
  - `features/<name>/components/<X>.tsx` — feature-local sub-components
    that are **not** reused outside the feature.
  - `features/<name>/__tests__/` — feature-local tests.
  - `features/<name>/index.ts` — barrel if needed.
- `components/` is reserved for **shared primitives** — UI that is (or
  could reasonably be) consumed by more than one feature.
  - `components/ui/`        — design-system primitives (Card, Button, …).
  - `components/charts/`    — reusable Plotly wrappers.
  - `components/common/`    — shared layout, breadcrumbs, skeletons.
  - `components/visualizations/` — ML-specific viz primitives (ALE, ICE,
    PDP).

## Why

Before this convention, `components/tuning/TuningExplorer.tsx` lived
under `components/` even though it was owned exclusively by the
dashboard's Tuning page. Meanwhile `features/reconcile/`,
`features/stacks/`, and `features/story/` had already adopted the
feature-local layout. The mix made it hard to reason about ownership:

- Deleting a feature meant grepping both folders.
- New contributors had to guess which layout to follow.
- The tuning components/index.ts was the only consumer of the folder's
  `TuningExplorer`, so the extra hop through `components/` added noise
  without adding reuse.

## The PoC migration

`components/tuning/TuningExplorer.tsx` → `features/tuning/components/TuningExplorer.tsx`
(plus its `index.ts`).

- Relative imports inside the file were updated from `../ui/...` and
  `../../store/...` to `../../../components/ui/...` and
  `../../../store/...` respectively.
- The lazy loader in `App.tsx` now points at
  `./features/tuning/components/TuningExplorer`.
- `npm run build` succeeds; existing Vitest suites are unaffected.

## When to prefer `components/`

Only when the component is **actually shared** across ≥ 2 features or is
a design-system primitive that should be discoverable via the barrel
exports in `components/ui/`, `components/charts/`, etc. If the single
consumer is a feature, keep it inside that feature's folder.

## Gradual adoption

This is a PoC — we migrated one feature to demonstrate the pattern and
document the trade-offs. Future touch-ups should migrate one feature per
PR, not a wholesale tree rewrite. Candidate migrations (in rough order
of value vs. effort):

1. `components/interpret/*` → `features/dashboard/components/interpret/*`
   (single consumer: `ModelDetailsTab.tsx`).
2. `components/panels/*` / `components/filters/*` — case-by-case, check
   for shared use before moving.
3. `components/workflow/*` — these are genuinely shared between the
   Builder and the Dashboard's "re-edit workflow" flow, so they should
   probably stay under `components/`.

## Enforcement

There is no linter rule yet — lint warnings would fight real-world
migrations that are in-flight. Review PR diffs manually and reference
this document when rejecting new files placed in `components/<feature>/`.
