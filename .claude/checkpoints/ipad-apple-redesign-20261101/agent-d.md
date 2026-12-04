```json
{
  "files_touched": [
    ".claude/checkpoints/ipad-apple-redesign-20261101/agent-d.md",
    "react-dashboard/docs/ipad-apple-redesign/README.md",
    "react-dashboard/docs/ipad-apple-redesign/04-priority-change-list.md",
    "react-dashboard/docs/ipad-apple-redesign/05-pr-file-plan.md",
    "react-dashboard/docs/ipad-apple-redesign/06-hf-redeploy-checklist.md"
  ],
  "status": "done",
  "l3_objective": "Write a docs-only prioritized change list, PR file plan, and supervised Hugging Face Space redeploy checklist that covers every react-dashboard route, without implementing UI or redeploying.",
  "unresolved": [
    "Merge from Agent A `00-design-system.md` and `01-shell-chrome.md` when available.",
    "Merge from Agent B `02-workflow-exploration-feature-selection.md` when available.",
    "Merge from Agent C `03-dashboard-tabs-shared-panels.md` when available.",
    "Human confirmation is still required before any implementation pull request is merged and before `deploy_to_hf.py` uploads."
  ]
}
```

# Agent D — priority list, file plan, redeploy checklist

Sprint: `ipad-apple-redesign-20261101`. Docs only. No UI implementation, no merge of implementation pull requests, and `react-dashboard/deploy/deploy_to_hf.py` was not run.

## Files created

- `react-dashboard/docs/ipad-apple-redesign/README.md` — package index and how to read `00`–`06`.
- `react-dashboard/docs/ipad-apple-redesign/04-priority-change-list.md` — single P0/P1/P2 list plus route inventory checklist.
- `react-dashboard/docs/ipad-apple-redesign/05-pr-file-plan.md` — existing vs new paths, lint/build gates, **confirm** on irreversible steps.
- `react-dashboard/docs/ipad-apple-redesign/06-hf-redeploy-checklist.md` — later path only: `npm run build` then `deploy_to_hf.py`. Space `helwyr55/py-tidymodels-dashboard`. No CI git-push.

Sibling design docs are not on this branch. The index names the expected `00`–`03` files and tells the reader to merge them when they land.

## Decisions

- P0 is the four brief gaps that match the shell: drawer/sheet springs plus drag, 44pt hit targets, iPad orientation breakpoints (not width-only `md`/`lg`), and glass hierarchy with scroll-under chrome.
- Canonical routes are 13. `App.tsx` switches cover 11 tab cases. `/exploration` and `/feature-selection` render outside those switches and still have checklist rows.
- `PlateEyebrow` kickers omit `forecast` and `featureSelection` (11 keys, 13 routes). Called out as P1 on the page-title surface.
- The filter drawer already uses a spring (`damping: 25`, `stiffness: 300`) but it is not a drag handoff, and the nav drawer and modal still use fixed durations. P0 unifies them.
- This markdown package is not in the Space upload allow-list. Shipping the visual redesign still requires a later frontend build plus `deploy_to_hf.py`.

## Verification command outputs

Command (route union from `navigationStore.ts` plus `locationToPath` sections):

```
WORKFLOW_TABS 2 ['data', 'build']
DASHBOARD_TABS 9 ['details', 'comparison', 'leaderboard', 'tuning', 'forecast', 'whatif', 'reconcile', 'reports', 'signals']
MainSection 'workflow' | 'exploration' | 'dashboard' | 'featureSelection'
CANONICAL_ROUTE_COUNT 13
APP_WORKFLOW_CASES ['data', 'build']
APP_DASHBOARD_CASES ['details', 'comparison', 'leaderboard', 'tuning', 'forecast', 'whatif', 'reconcile', 'reports', 'signals']
APP_SWITCH_CASE_TOTAL 11
locationToPath cases ['workflow', 'exploration', 'featureSelection', 'dashboard']
```

`rg -c "case '" react-dashboard/frontend/src/navigation/routes.ts react-dashboard/frontend/src/App.tsx`:

```
react-dashboard/frontend/src/App.tsx:11
react-dashboard/frontend/src/navigation/routes.ts:4
```

`routes.ts` case lines: 48 `workflow`, 50 `exploration`, 52 `featureSelection`, 54 `dashboard`.

`App.tsx` case lines: 207 `data`, 213 `build`, 242 `details`, 248 `comparison`, 254 `leaderboard`, 260 `tuning`, 266 `forecast`, 272 `whatif`, 278 `reconcile`, 284 `reports`, 290 `signals`.

Checklist in `04-priority-change-list.md`: **13 route rows** (matches `CANONICAL_ROUTE_COUNT 13`). Non-route inventory is additional: 14 chrome rows and 7 shared-panel rows.

Every path marked existing in `05-pr-file-plan.md` was checked with `[ -f ]` on this branch (all `EXISTS`). Paths marked **new** are not on `main`.

`deploy_to_hf.py` was not executed. `npm run lint` and `npm run build` were not run; this change is markdown only. Later implementation must run both.
