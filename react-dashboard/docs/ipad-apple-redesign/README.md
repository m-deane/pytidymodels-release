# iPad 12.9 Safari redesign package

Written redesign for Tidymodels Studio (`react-dashboard`) on Apple iPad 12.9 Safari, portrait and landscape, light and dark. The bar is a fluid interface: interruptible motion, direct manipulation, a clear material stack, and type that stays legible under the system text size. The ML workflow stays intact. This folder is the written package. It does not change the running UI.

## What to read

| File | Owner | What it is |
|---|---|---|
| `00-design-system.md` | Agent A | Type, color, materials, springs, spacing, iPad breakpoints. Merge from Agent A when available. |
| `01-shell-chrome.md` | Agent A | Header, sidebar, drawers, overlays, backdrop, page title. Merge from Agent A when available. |
| `02-workflow-exploration-feature-selection.md` | Agent B | `/workflow/data`, `/workflow/build`, `/exploration`, `/feature-selection`, including wireframe descriptions. Merge from Agent B when available. |
| `03-dashboard-tabs-shared-panels.md` | Agent C | All nine dashboard routes plus shared charts, tables, filters, and export. Merge from Agent C when available. |
| `04-priority-change-list.md` | Agent D | One P0 / P1 / P2 list covering every surface, plus the route inventory checklist. |
| `05-pr-file-plan.md` | Agent D | Exact frontend paths a later implementation would edit, new vs existing, and the lint/build gates. |
| `06-hf-redeploy-checklist.md` | Agent D | The later Space update. Not done in this package. |

Read `00` through `03` for look and layout. Read `04` for order of work. Read `05` before opening an implementation pull request. Read `06` only when that pull request is merged and a person is ready to update the live Space.

If a sibling file disagrees with a token name or a wireframe, the sibling file wins for that surface. `04`–`06` still set priority, the file list, and the deploy gate. Where `00` is not on the branch yet, `04` uses the working assumptions below so an implementer is not blocked.

## Working assumptions until `00`–`03` land

- Interactive chrome (nav drawer, filter drawer, modals, tab panel) uses framer-motion springs. GSAP stays on non-gesture reveals.
- Sheet and drawer springs are critically damped during a tap. Bounce appears only when a flick's release velocity calls for it.
- Body and chrome type lead with `system-ui` / `-apple-system`. Space Grotesk stays on the wordmark. Tracking tightens on display sizes and stays near zero on body.
- iPad layout follows orientation, not only Tailwind `md` (768px) and `lg` (1024px). Labeled navigation in both orientations on 12.9. Denser cards in portrait. Full-bleed charts in landscape.
- Sidebar glass is heavier than the header. Page content scrolls under the header, with a fade at the scroll edge.
- Touch targets are at least 44×44 points on coarse pointers. This is a recommendation, not a reason to reject the package.

## Supervised gates, in plain words

A person has to say yes before anything irreversible happens.

- This package does not change components, styles, or the live site.
- Later implementation pull requests may be opened from `05-pr-file-plan.md`. Do not merge one until a person confirms that pull request.
- Updating Hugging Face Space `helwyr55/py-tidymodels-dashboard` is a separate later step in `06-hf-redeploy-checklist.md`. Do not upload until a person confirms that step.
- GitHub Actions must not git-push this repo to the Space. The only upload path is `react-dashboard/deploy/deploy_to_hf.py` after `cd react-dashboard/frontend && npm run build`.
- Any later implementation must pass `npm run lint` and `npm run build` in `react-dashboard/frontend` before it is a candidate to merge.

## Device

iPad 12.9 Safari. Logical size is about 1024×1366 portrait and 1366×1024 landscape, plus safe area and browser chrome. Check light and dark (`data-theme="light"` for light; dark is the default with the attribute removed).

## What this package does not ship to the Space

`react-dashboard/docs/` is not in the upload set inside `deploy_to_hf.py`, except `docs/reviews/feature-selection-catalogue.md`. These markdown files stay in the git repo. The Space changes only after a frontend build and a confirmed upload.
